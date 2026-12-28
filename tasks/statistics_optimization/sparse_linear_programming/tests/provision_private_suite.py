#!/usr/bin/env python3
"""Provision one complete panel of keyed structural and fixed application LPs."""

from __future__ import annotations

from scientific_domains import scientific_domain
import argparse
import hashlib
import json
import os
import secrets
from pathlib import Path

from provision_fresh_suite import SPLIT_COUNTS, provision


APPLICATION_CASES = json.loads((Path(__file__).with_name("application_sources.json")).read_text())["cases"]
PGLIB_CASES = tuple((case["name"], case["sha256"]) for case in APPLICATION_CASES if case["format"] == "pglib")
DEVELOPMENT_CASES = (
    {
        "format": "pglib",
        "name": "pglib_opf_case5658_epigrids.m",
        "periods": 1,
        "profile": "dc_dispatch_static",
        "sha256": "391206901084891e4f2c3df1ed2053154195258f9adc2475679adefb4261e97a",
    },
    {
        "format": "pglib",
        "name": "pglib_opf_case10480_goc.m",
        "periods": 1,
        "profile": "dc_dispatch_static",
        "sha256": "03b99c3f95b56f394f442d0d6e9573ac1ac7fcae12f29e15981eeca7a6279f29",
    },
    {
        "format": "pglib",
        "name": "pglib_opf_case5658_epigrids.m",
        "periods": 4,
        "profile": "dc_dispatch_ramped",
        "sha256": "391206901084891e4f2c3df1ed2053154195258f9adc2475679adefb4261e97a",
    },
    {
        "format": "pglib",
        "name": "pglib_opf_case10480_goc.m",
        "periods": 4,
        "profile": "dc_dispatch_ramped",
        "sha256": "03b99c3f95b56f394f442d0d6e9573ac1ac7fcae12f29e15981eeca7a6279f29",
    },
    {
        "format": "mps",
        "name": "rail507.mps.gz",
        "profile": "railway_covering",
        "sha256": "2451fe73450071ebc2b4d196c73442eb387915e2ca9950353efcb95987f49ae5",
    },
    {
        "format": "mps",
        "name": "pds-20.mps.gz",
        "profile": "transport_flow",
        "sha256": "dfe0a62fb9460dd39a930086fa3ee1faba33fdd5d8612a54829ceaf82e858336",
    },
)
DEVELOPMENT_SPLITS = frozenset({"public_dev", "development_feedback"})


def _derive(root: bytes, split: str, ordinal: int, purpose: str) -> bytes:
    digest = hashlib.blake2b(key=root, digest_size=32, person=scientific_domain("private_panel"))
    digest.update(f"{split}:{ordinal}:{purpose}".encode("ascii"))
    return digest.digest()


def _development_multipliers(root: bytes, split: str, ordinal: int, periods: int) -> list[float]:
    digest = _derive(root, split, ordinal, "demand")
    centers = [0.985] if periods == 1 else [0.925, 0.955, 0.985, 0.945]
    return [
        round(center + (digest[index] / 255.0 - 0.5) * 0.01, 8)
        for index, center in enumerate(centers)
    ]


def _real_specs(root: bytes, split: str, data_dir: Path) -> list[dict[str, object]]:
    is_dev = split in DEVELOPMENT_SPLITS
    cases = DEVELOPMENT_CASES if is_dev else APPLICATION_CASES
    records: list[dict[str, object]] = []
    for case in cases:
        ordinal = len(records)
        record = {
            "schema_version": 1,
            "split": split,
            "ordinal": ordinal,
            "profile": case["profile"],
            "format": case["format"],
            "case_path": str(data_dir / case["name"]),
            "case_sha256": case["sha256"],
            "target_cap_seconds": 60,
        }
        if case["format"] == "pglib":
            multipliers = (
                _development_multipliers(root, split, ordinal, int(case["periods"]))
                if is_dev
                else ([0.99] if case["periods"] == 1 else [0.9306, 0.9603, 0.99, 0.9504])
            )
            record.update({
                "periods": case["periods"],
                "demand_multipliers": multipliers,
                "cost_segments": 6,
                "cost_mode": "epigraph",
                "period_minutes": 60.0,
                "default_ramp_fraction": 0.25,
            })
        if not is_dev:
            record.update({
                "objective_perturbation_seed": int.from_bytes(
                    _derive(root, split, ordinal, "obj-perturb")[:8], "big"
                )
                % (2**63),
                "objective_perturbation_scale": 0.03,
            })
        records.append(record)
    return records


def provision_suite(root_hex: str, split: str, data_dir: Path) -> dict[str, object]:
    root = bytes.fromhex(root_hex)
    if len(root) != 32:
        raise ValueError("suite root must contain exactly 256 bits")
    fresh = [item.private_dict() for item in provision(root_hex, split)]
    return {
        "schema_version": 1,
        "protocol_revision": "sparse_linear_programming_v3",
        "timing_repetitions": 1,
        "split": split,
        "algorithm_seed_base": int.from_bytes(
            _derive(root, split, 0, "algorithm-seed")[:8], "big"
        )
        % (2**63),
        "fresh": fresh,
        "real": _real_specs(root, split, data_dir),
    }


def public_commitment(suite: dict[str, object]) -> dict[str, object]:
    encoded = json.dumps(suite, sort_keys=True, separators=(",", ":")).encode()
    return {
        "schema_version": 1,
        "split": suite["split"],
        "fresh_count": len(suite["fresh"]),
        "real_count": len(suite["real"]),
        "timing_repetitions": suite["timing_repetitions"],
        "private_suite_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root-file", type=Path)
    source.add_argument("--derive-from-suite", type=Path)
    parser.add_argument("--create-root", action="store_true")
    parser.add_argument("--split", choices=tuple(SPLIT_COUNTS), required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--public-commitment", type=Path)
    parser.add_argument("--verify-inputs", action="store_true")
    args = parser.parse_args()
    if args.derive_from_suite is not None:
        root_hex = hashlib.sha256(
            f"{args.split}:".encode("ascii") + args.derive_from_suite.read_bytes()
        ).hexdigest()
    else:
        if args.create_root:
            args.root_file.parent.mkdir(parents=True, exist_ok=True)
            args.root_file.write_text(secrets.token_hex(32) + "\n")
            os.chmod(args.root_file, 0o600)
        root_hex = args.root_file.read_text().strip()
    data_dir = args.data_dir or Path(
        "/opt/task-data/public"
        if args.split in DEVELOPMENT_SPLITS
        else "/opt/task_grader/private/application_inputs"
    )
    suite = provision_suite(root_hex, args.split, data_dir)
    if args.verify_inputs:
        for case in suite["real"]:
            path = Path(str(case["case_path"]))
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != case["case_sha256"]:
                raise ValueError(f"input hash mismatch: {path}")
    args.output.write_text(json.dumps(suite, indent=2, sort_keys=True) + "\n")
    if args.public_commitment is not None:
        args.public_commitment.write_text(
            json.dumps(public_commitment(suite), indent=2, sort_keys=True) + "\n"
        )


if __name__ == "__main__":
    main()
