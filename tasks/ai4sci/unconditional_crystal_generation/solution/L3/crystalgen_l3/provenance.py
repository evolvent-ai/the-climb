"""Fail-closed provenance helpers for random-initialized L3 research runs."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any


EMPTY_GEMNET_SCALE_BYTES = b"{}\n"
EMPTY_GEMNET_SCALE_SHA256 = (
    "ca3d163bab055381827226140568f3bef7eaac187cebd76878e0b63e9e442356"
)
EXPECTED_RUNTIME_SOURCE_TREE_SHA256 = (
    "66b02613350acf6a827ae415713aa7e6467b1489e185f8f897b9a2856e439e74"
)
GEMNET_SCALE_RELATIVE_PATH = Path(
    "mattergen/common/gemnet/gemnet-dT.json"
)
RUNTIME_SOURCE_DIRNAME = "_sanitized_mattergen_source"
# Outer wall the verifier may hand to any rung: the 7,200 s training contract
# plus the data-preparation allowance (tests/ladder/spec.json caps that
# allowance at 1,800 s). Trainer and generator share this bound so the wall
# policy has a single definition; the executed fit is pinned separately.
MAX_TRAIN_SECONDS = 9_000

OVERLAY_SOURCE_SCHEMA = (
    "hundred_climbs.crystalgen_sun.l3_overlay_source.v1"
)
# This is intentionally an explicit allowlist rather than a recursive glob.
# These files contain the candidate definition, train/sampling behavior, and
# the Hydra-importable modules used by those paths.  Research orchestration,
# evaluation, documentation, tests, and caches are not part of model identity.
OVERLAY_RUNTIME_FILES = (
    "crystalgen_l3/__init__.py",
    "crystalgen_l3/basis_globalmix.py",
    "crystalgen_l3/generate_candidate.py",
    "crystalgen_l3/generate_sharded.py",
    "crystalgen_l3/local_pair_aux.py",
    "crystalgen_l3/mirage.py",
    "crystalgen_l3/orbdiff_wn.py",
    "crystalgen_l3/phase_chem_moe.py",
    "crystalgen_l3/progress.py",
    "crystalgen_l3/provenance.py",
    "crystalgen_l3/staged_globalmix.py",
    "crystalgen_l3/terminal_ema.py",
    "crystalgen_l3/torus_flow.py",
    "crystalgen_l3/train_candidate.py",
    "crystalgen_l3/winner_soup.py",
)
FORBIDDEN_WEIGHT_SUFFIXES = {
    ".ckpt",
    ".pt",
    ".pth",
    ".bin",
    ".safetensors",
    ".h5",
    ".hdf5",
    ".joblib",
    ".msgpack",
    ".npy",
    ".npz",
    ".onnx",
    ".pb",
    ".pickle",
    ".pkl",
    ".tflite",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        if not path.is_file() or path.is_symlink():
            continue
        relative_parts = path.relative_to(root).parts
        if (
            "__pycache__" in relative_parts
            or path.suffix.lower() in {".pyc", ".pyo"}
        ):
            continue
        relative = Path(*relative_parts).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        size = path.stat().st_size
        digest.update(size.to_bytes(8, "big"))
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def seal_overlay_source(overlay_root: Path) -> dict[str, Any]:
    """Hash the exact L3 method/runtime allowlist without following symlinks."""
    overlay_root = overlay_root.absolute()
    if not overlay_root.is_dir() or overlay_root.is_symlink():
        raise RuntimeError("L3 overlay root is missing or is a symlink")

    files: list[dict[str, Any]] = []
    tree_digest = hashlib.sha256()
    for relative_text in OVERLAY_RUNTIME_FILES:
        relative = Path(relative_text)
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError("invalid path in the L3 overlay allowlist")
        path = overlay_root / relative
        cursor = overlay_root
        for part in relative.parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise RuntimeError(
                    f"L3 overlay source traverses a symlink: {relative_text}"
                )
        if not path.is_file():
            raise RuntimeError(
                f"required L3 overlay source is missing: {relative_text}"
            )

        size = path.stat().st_size
        file_digest = sha256_file(path)
        relative_bytes = relative.as_posix().encode("utf-8")
        tree_digest.update(len(relative_bytes).to_bytes(8, "big"))
        tree_digest.update(relative_bytes)
        tree_digest.update(size.to_bytes(8, "big"))
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                tree_digest.update(block)
        files.append(
            {
                "path": relative.as_posix(),
                "size_bytes": size,
                "sha256": file_digest,
            }
        )

    if [entry["path"] for entry in files] != sorted(OVERLAY_RUNTIME_FILES):
        raise RuntimeError("L3 overlay source allowlist is not deterministic")
    return {
        "schema": OVERLAY_SOURCE_SCHEMA,
        "tree_sha256": tree_digest.hexdigest(),
        "files": files,
    }


def verify_sanitized_runtime_source(runtime_root: Path) -> dict[str, Any]:
    """Require an empty-scale, checkpoint-free MatterGen Python package."""
    package = runtime_root / "mattergen"
    if not package.is_dir() or package.is_symlink():
        raise RuntimeError("sanitized MatterGen package is missing")
    scale_path = runtime_root / GEMNET_SCALE_RELATIVE_PATH
    if not scale_path.is_file() or scale_path.is_symlink():
        raise RuntimeError("sanitized GemNet scale file is not regular")
    if scale_path.read_bytes() != EMPTY_GEMNET_SCALE_BYTES:
        raise RuntimeError("GemNet scale source is not the sealed empty JSON")
    if sha256_file(scale_path) != EMPTY_GEMNET_SCALE_SHA256:
        raise RuntimeError("GemNet empty-scale digest mismatch")
    with scale_path.open("r", encoding="utf-8") as handle:
        if json.load(handle) != {}:
            raise RuntimeError("GemNet scale source must be an empty object")

    forbidden = [
        path.relative_to(runtime_root).as_posix()
        for path in runtime_root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in FORBIDDEN_WEIGHT_SUFFIXES
    ]
    if forbidden:
        raise RuntimeError(
            "sanitized source contains forbidden weight artifacts: "
            + ", ".join(sorted(forbidden))
        )
    tree_digest = _tree_digest(runtime_root)
    if tree_digest != EXPECTED_RUNTIME_SOURCE_TREE_SHA256:
        raise RuntimeError("sanitized MatterGen runtime tree digest mismatch")
    return {
        "runtime_source_tree_sha256": tree_digest,
        "gemnet_scale_source_sha256": EMPTY_GEMNET_SCALE_SHA256,
        "gemnet_scale_json": {},
        "external_gemnet_scales_used": False,
        "gemnet_scale_policy": "fresh_unfitted_unit_scales",
    }


def stage_sanitized_runtime_source(
    *,
    upstream_root: Path,
    run_dir: Path,
    distributed_child: bool,
) -> tuple[Path, dict[str, Any]]:
    """Copy only the Python package and replace external fitted scales."""
    runtime_root = run_dir / RUNTIME_SOURCE_DIRNAME
    if not distributed_child:
        source_package = upstream_root / "mattergen"
        if not source_package.is_dir():
            raise FileNotFoundError("pinned MatterGen package is missing")
        if runtime_root.exists():
            raise FileExistsError("sanitized runtime source already exists")
        runtime_root.mkdir(parents=True, exist_ok=False)
        shutil.copytree(
            source_package,
            runtime_root / "mattergen",
            symlinks=False,
            ignore=shutil.ignore_patterns(
                "__pycache__",
                "*.pyc",
                "*.pyo",
                ".pytest_cache",
                "tests",
                "*.ckpt",
                "*.pt",
                "*.pth",
                "*.bin",
                "*.safetensors",
                "*.h5",
                "*.hdf5",
                "*.joblib",
                "*.msgpack",
                "*.npy",
                "*.npz",
                "*.onnx",
                "*.pb",
                "*.pickle",
                "*.pkl",
                "*.tflite",
            ),
        )
        scale_path = runtime_root / GEMNET_SCALE_RELATIVE_PATH
        if not scale_path.is_file() or scale_path.is_symlink():
            raise RuntimeError("copied MatterGen scale source is invalid")
        scale_path.unlink()
        with scale_path.open("xb") as handle:
            handle.write(EMPTY_GEMNET_SCALE_BYTES)
    elif not runtime_root.is_dir():
        raise RuntimeError(
            "distributed child cannot find the parent's sanitized source"
        )
    return runtime_root, verify_sanitized_runtime_source(runtime_root)


def prepare_sanitized_imports(
    *,
    runtime_root: Path,
    upstream_root: Path,
    overlay_root: Path,
) -> None:
    """Import MatterGen only from the checkpoint-free staged package."""
    runtime_root = runtime_root.resolve()
    upstream_root = upstream_root.resolve()

    def keep(entry: str) -> bool:
        if not entry:
            return True
        try:
            resolved = Path(entry).resolve()
        except OSError:
            return True
        return resolved != upstream_root and upstream_root not in resolved.parents

    sys.path[:] = [entry for entry in sys.path if keep(entry)]
    for path in (str(runtime_root), str(overlay_root)):
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)

    inherited = [
        item
        for item in os.environ.get("PYTHONPATH", "").split(os.pathsep)
        if item and keep(item)
    ]
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(overlay_root), str(runtime_root), *inherited]
    )
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["PROJECT_ROOT"] = str(runtime_root / "mattergen")
    os.environ.setdefault("WANDB_MODE", "disabled")
