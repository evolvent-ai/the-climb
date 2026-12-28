"""Install and bind complete editable reference submissions for calibration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

from pipeline.step_1_submission import FIXED_FILES

METHODS = ("baseline", "L1", "L2", "L3")


def reference_files(tests: Path, method: str) -> dict[str, Path]:
    if method not in METHODS:
        raise ValueError("unknown reference method")
    handout = tests / "_handout"
    files = {
        "candidate.py": handout / "candidate.py",
        "config.yaml": handout / "config.yaml",
    }
    if method != "baseline":
        directory = tests / "_solution" / method
        if not directory.is_dir() or directory.is_symlink():
            raise ValueError("reference directory is unavailable")
        for source in directory.iterdir():
            if source.suffix == ".py" or source.name == "config.yaml":
                if source.name in FIXED_FILES:
                    raise ValueError(
                        "reference attempts to replace the fixed interface"
                    )
                files[source.name] = source
        if files["candidate.py"].parent != directory:
            raise ValueError("reference candidate.py is missing")
    if any(not p.is_file() or p.is_symlink() for p in files.values()):
        raise ValueError("reference source must contain regular files")
    return dict(sorted(files.items()))


def reference_manifest(tests: Path, method: str) -> dict:
    files = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in reference_files(tests, method).items()
    }
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return {"source_files": files, "source_sha256": hashlib.sha256(encoded).hexdigest()}


def install_reference(tests: Path, method: str, destination: Path) -> None:
    for source in (tests / "_handout").iterdir():
        if source.is_file():
            shutil.copy2(source, destination / source.name)
    for name, source in reference_files(tests, method).items():
        shutil.copy2(source, destination / name)
