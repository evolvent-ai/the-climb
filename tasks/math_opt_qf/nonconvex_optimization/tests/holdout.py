"""Fresh stratified transformed-Rosenbrock suites for black-box grading."""

from __future__ import annotations

import hashlib
import json

from landscape_core import LANDSCAPE_FAMILIES, STRATA, make_instance

SUITE_VERSION = "rosenbrock-v7"
SPLIT_REPETITIONS = {"feedback": 2, "release": 2}


def _derived_seed(root_seed: int, split: str, stratum: str, ordinal: int) -> int:
    payload = f"{SUITE_VERSION}:{root_seed}:{split}:{stratum}:{ordinal}".encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=16).digest(), "big")


def optimizer_seed(root_seed: int, run_index: int) -> int:
    """Derive an opaque replayable seed without exposing split or stratum."""
    if run_index < 0:
        raise ValueError("run index must be nonnegative")
    payload = f"optimizer:{SUITE_VERSION}:{root_seed}:{run_index}".encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


def optimizer_seeds(root_seed: int, count: int) -> list[int]:
    if count < 0:
        raise ValueError("seed count must be nonnegative")
    return [optimizer_seed(root_seed, index) for index in range(count)]


def _suite_layout(split: str) -> list[tuple[str, int]]:
    try:
        repetitions = SPLIT_REPETITIONS[split]
    except KeyError as exc:
        raise ValueError(f"unknown split: {split}") from exc
    return [
        (stratum, ordinal)
        for stratum in STRATA
        for ordinal in range(1, repetitions + 1)
    ]


def generate_suite(split: str, root_seed: int) -> list[dict]:
    instances = []
    for index, (stratum, ordinal) in enumerate(_suite_layout(split)):
        seed = _derived_seed(root_seed, split, stratum, ordinal)
        family = LANDSCAPE_FAMILIES[(index + index // 6) % len(LANDSCAPE_FAMILIES)]
        instances.append(
            make_instance(
                seed,
                stratum=stratum,
                instance_id=f"hidden-{stratum.lower()}-{ordinal:02d}",
                family=family,
            )
        )
    return instances


def replay_manifest(
    root_seed: int,
    split: str,
    instances: list[dict],
    *,
    generator_revision_sha256: str,
) -> dict:
    """Build a grader-side manifest sufficient to replay and audit one suite."""
    layout = _suite_layout(split)
    if len(instances) != len(layout):
        raise ValueError("instance count does not match split layout")
    seeds = optimizer_seeds(root_seed, len(instances))
    records = []
    for index, (instance, (stratum, ordinal), opt_seed) in enumerate(
        zip(instances, layout, seeds, strict=True)
    ):
        instance_id = f"hidden-{stratum.lower()}-{ordinal:02d}"
        if (
            instance.get("instance_id") != instance_id
            or instance.get("stratum") != stratum
        ):
            raise ValueError(
                f"instance {index} does not match deterministic suite layout"
            )
        encoded = json.dumps(
            instance,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        records.append(
            {
                "run_index": index,
                "instance_id": instance_id,
                "stratum": stratum,
                "ordinal": ordinal,
                "instance_seed_hex": f"{_derived_seed(root_seed, split, stratum, ordinal):032x}",
                "optimizer_seed": opt_seed,
                "instance_sha256": hashlib.sha256(encoded).hexdigest(),
            }
        )
    manifest = {
        "schema_version": 1,
        "suite_version": SUITE_VERSION,
        "split": split,
        "root_seed_hex": f"{root_seed:032x}",
        "generator_revision_sha256": generator_revision_sha256,
        "optimizer_seed_derivation": "blake2b-64(root_seed,run_index)",
        "instances": records,
    }
    canonical = json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    manifest["fingerprint_sha256"] = hashlib.sha256(canonical).hexdigest()
    return manifest
