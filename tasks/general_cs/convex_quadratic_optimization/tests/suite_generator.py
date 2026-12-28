"""Versioned eight-profile QCQP suite for loop-test and final scoring."""

from __future__ import annotations

import gc
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

from problem_core import PROFILES, build_case, save_case, save_certificate

import numpy as np

SUITE_VERSION = "structured-qcqp-v7"
SPLIT_REPETITIONS = {"release": 4}


def _seed(root_seed: int, split: str, profile: str, ordinal: int, purpose: str) -> int:
    payload = (
        f"{SUITE_VERSION}:{root_seed}:{split}:{profile}:{ordinal}:{purpose}"
    ).encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


def optimizer_seed(root_seed: int, run_index: int) -> int:
    """Derive a replayable seed that exposes no split or profile label."""
    if run_index < 0:
        raise ValueError("run index must be nonnegative")
    payload = f"optimizer:{SUITE_VERSION}:{root_seed}:{run_index}".encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


def suite_fingerprint(root_seed: int, split: str) -> str:
    payload = f"fingerprint:{SUITE_VERSION}:{root_seed}:{split}".encode()
    return hashlib.sha256(payload).hexdigest()


def _arrays_content_sha256(arrays: Iterable[tuple[str, np.ndarray]]) -> str:
    """Hash named arrays supplied in canonical name order."""
    digest = hashlib.sha256()
    for name, value in arrays:
        array = np.ascontiguousarray(value)
        metadata = json.dumps(
            {"dtype": array.dtype.str, "name": name, "shape": array.shape},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
        digest.update(len(metadata).to_bytes(8, "big"))
        digest.update(metadata)
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _npz_content_sha256(path: str | Path) -> str:
    """Hash NPZ array content independently of ZIP container metadata."""
    with np.load(path, allow_pickle=False) as archive:
        return _arrays_content_sha256(
            (name, archive[name]) for name in sorted(archive.files)
        )


def realized_coefficients_sha256(case: dict) -> str:
    """Bind regenerated operators to the exact arrays checked at image build."""
    names = (
        "constraint_diag", "constraint_factor", "constraint_linear",
        "objective_diag", "objective_factor", "row_scale",
    )
    return _arrays_content_sha256((name, case[name]) for name in names)


def generate_suite(split: str, root_seed: int, output_dir: str | Path) -> list[dict]:
    if split not in SPLIT_REPETITIONS:
        raise ValueError(f"unknown split: {split}")
    root = Path(output_dir)
    cases_dir = root / "cases"
    certificates_dir = root / "certificates"
    cases_dir.mkdir(parents=True, exist_ok=True)
    certificates_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for profile, spec in PROFILES.items():
        stem = profile.lower().replace("-", "_")
        for ordinal in range(1, SPLIT_REPETITIONS[split] + 1):
            case, certificate = build_case(
                spec,
                _seed(root_seed, split, profile, ordinal, "coefficients"),
                _seed(root_seed, split, profile, ordinal, "planting"),
            )
            case_path = cases_dir / f"{stem}_{ordinal:02d}.npz"
            certificate_path = certificates_dir / f"{stem}_{ordinal:02d}_kkt.npz"
            save_case(case_path, case)
            save_certificate(certificate_path, certificate)
            records.append(
                {
                    "profile": profile,
                    "ordinal": ordinal,
                    "case_path": str(case_path),
                    "certificate_path": str(certificate_path),
                    "realized_coefficients_sha256": realized_coefficients_sha256(case),
                }
            )
            del case, certificate
            gc.collect()
    return records


def replay_manifest(
    root_seed: int,
    split: str,
    records: list[dict],
    *,
    generator_revision_sha256: str,
) -> dict:
    """Build the grader-private receipt needed to replay one exact suite."""
    if split not in SPLIT_REPETITIONS:
        raise ValueError(f"unknown split: {split}")
    layout = [
        (profile, ordinal)
        for profile in PROFILES
        for ordinal in range(1, SPLIT_REPETITIONS[split] + 1)
    ]
    if len(records) != len(layout):
        raise ValueError("record count does not match deterministic suite layout")
    instances = []
    for index, (record, (profile, ordinal)) in enumerate(
        zip(records, layout, strict=True)
    ):
        if record.get("profile") != profile or int(record.get("ordinal", 0)) != ordinal:
            raise ValueError(
                f"record {index} does not match deterministic suite layout"
            )
        instances.append(
            {
                "run_index": index,
                "profile": profile,
                "ordinal": ordinal,
                "coefficient_seed": _seed(
                    root_seed, split, profile, ordinal, "coefficients"
                ),
                "planting_seed": _seed(root_seed, split, profile, ordinal, "planting"),
                "optimizer_seed": optimizer_seed(root_seed, index),
                "case_sha256": _npz_content_sha256(record["case_path"]),
                "certificate_sha256": _npz_content_sha256(record["certificate_path"]),
                "realized_coefficients_sha256": record["realized_coefficients_sha256"],
            }
        )
    manifest = {
        "schema_version": 1,
        "suite_version": SUITE_VERSION,
        "split": split,
        "root_seed_hex": f"{root_seed:032x}",
        "generator_revision_sha256": generator_revision_sha256,
        "optimizer_seed_derivation": "blake2b-64(root_seed,run_index)",
        "instances": instances,
    }
    canonical = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    manifest["fingerprint_sha256"] = hashlib.sha256(canonical).hexdigest()
    return manifest
