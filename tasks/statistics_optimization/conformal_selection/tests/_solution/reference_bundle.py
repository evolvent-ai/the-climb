"""One source of shared reference helpers, installed into each isolated arm."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

RUNGS = ("L1", "L2", "L3")


def files(root: Path, rung: str) -> dict[str, Path]:
    if rung not in RUNGS:
        raise ValueError("unknown rung")
    result = {"candidate.py": root / rung / "candidate.py", "config.yaml": root / rung / "config.yaml"}
    if rung in ("L1", "L2"):
        result.update({name: root / name for name in
                       ("prediction.py", "conformal.py", "posterior.py", "posterior-config.yaml")})
    else:
        result.update({path.relative_to(root / rung).as_posix(): path
                       for path in sorted((root / rung).rglob("*.py"))})
    return result


def bundle_sha256(root: Path, rung: str) -> str:
    manifest = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                for name, path in files(root, rung).items()}
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def materialize_bundle(root: Path, rung: str, destination: Path) -> None:
    for name, path in files(root, rung).items():
        if path.is_symlink() or not path.is_file():
            raise ValueError("reference source must be a regular file")
        (destination / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination / name)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("rung", choices=RUNGS)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    materialize_bundle(Path(__file__).resolve().parent, args.rung, args.destination)
