"""Provision reproducible private specs for the fresh synthetic LP track.

The root key belongs in private release evidence, never in the candidate image.
This module provisions specifications only; instance materialization and its
fingerprint happen in the trusted calibration worker.
"""

from __future__ import annotations

from scientific_domains import scientific_domain
import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path


PROFILES = (
    "network_transport",
    "block_angular",
    "packing_covering",
    "ill_conditioned_degenerate",
)
SPLIT_COUNTS = {
    "public_dev": 4,
    "development_feedback": 4,
    "private_calibration": 4,
    "private_release": 4,
}
SCALES = {
    "network_transport": (800_000, 3_000_000, 6_000_000),
    "block_angular": (800_000, 1_200_000, 15_000_000),
    "packing_covering": (1_000_000, 1_600_000, 40_000_000),
    "ill_conditioned_degenerate": (160_000, 220_000, 11_000_000),
}


@dataclass(frozen=True)
class FreshSpec:
    schema_version: int
    split: str
    ordinal: int
    profile: str
    rows: int
    columns: int
    target_nnz: int
    target_cap_seconds: int
    seed_hex: str

    def private_dict(self) -> dict[str, object]:
        return asdict(self)

    def public_dict(self) -> dict[str, object]:
        result = asdict(self)
        del result["seed_hex"]
        return result


def _root_bytes(root_hex: str) -> bytes:
    try:
        root = bytes.fromhex(root_hex)
    except ValueError as exc:
        raise ValueError("root must be hexadecimal") from exc
    if len(root) != 32:
        raise ValueError("root must contain exactly 256 bits")
    return root


def _derive(root: bytes, split: str, ordinal: int, purpose: str) -> bytes:
    digest = hashlib.blake2b(key=root, digest_size=32, person=scientific_domain("fresh_panel"))
    digest.update(f"{split}:{ordinal}:{purpose}".encode("ascii"))
    return digest.digest()


def provision(root_hex: str, split: str) -> list[FreshSpec]:
    if split not in SPLIT_COUNTS:
        raise ValueError(f"unknown split: {split}")
    root = _root_bytes(root_hex)
    count = SPLIT_COUNTS[split]
    offset = int.from_bytes(_derive(root, split, 0, "profile-order")[:2], "big") % 4
    specs: list[FreshSpec] = []
    for ordinal in range(count):
        profile = PROFILES[(ordinal + offset) % len(PROFILES)]
        rows, columns, target_nnz = SCALES[profile]
        if profile == "network_transport":
            assert target_nnz == 2 * columns
        seed = _derive(root, split, ordinal, "instance")[:16]
        specs.append(
            FreshSpec(
                schema_version=1,
                split=split,
                ordinal=ordinal,
                profile=profile,
                rows=rows,
                columns=columns,
                target_nnz=target_nnz,
                target_cap_seconds=60,
                seed_hex=seed.hex(),
            )
        )
    return specs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root-file", type=Path, required=True)
    parser.add_argument("--split", choices=tuple(SPLIT_COUNTS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root_hex = args.root_file.read_text().strip()
    specs = provision(root_hex, args.split)
    payload = {
        "schema_version": 1,
        "track": "fresh",
        "split": args.split,
        "specifications": [spec.private_dict() for spec in specs],
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
