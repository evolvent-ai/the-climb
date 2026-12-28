#!/usr/bin/env python3
"""Build and validate all three pinned data trees before they enter the image."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def checked_manifest(path: Path, expected_hash: str, expected_count: int) -> dict:
    encoded = path.read_bytes()
    actual = hashlib.sha256(encoded).hexdigest()
    if actual != expected_hash:
        raise ValueError(f"{path}: manifest sha256 {actual} != {expected_hash}")
    manifest = json.loads(encoded)
    chains = manifest["chains"]
    if (len(chains) != expected_count or len(set(chains)) != expected_count
            or set(chains) != set(manifest["lengths"])):
        raise ValueError(f"{path}: chain count or lengths do not match the pin")
    return manifest


def checked_structures(directory: Path, chains: set[str]) -> None:
    expected = {f"{cid}.cif.gz" for cid in chains}
    actual = {path.name for path in directory.iterdir()}
    if actual != expected:
        missing, extra = sorted(expected - actual), sorted(actual - expected)
        raise ValueError(f"{directory}: missing={missing[:5]}, extra={extra[:5]}")
    for name in sorted(expected):
        path = directory / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"{path}: expected a nonempty regular structure file")


def verify(out: Path, spec: dict, frozen: dict) -> dict:
    """Check every manifest, the exact file inventory, and the public boundary."""
    primary = spec["held_out"]
    expected_ood_hash = spec["secondary_held_out"]["manifest_sha256"]
    if frozen["manifest_sha256"] != expected_ood_hash:
        raise ValueError("date-split frozen list and ladder manifest pins disagree")
    public = out / "cath/data/cath"
    hidden = out / "cath/hidden"
    ood = out / "datesplit/hidden"
    manifests = {}
    paths = {
        "train": public / "manifests/train.json",
        "val": public / "manifests/val.json",
        "test": hidden / "manifest_test.json",
    }
    for split, path in paths.items():
        manifests[split] = checked_manifest(
            path, primary["manifest_sha256"][split], primary["admitted"][split],
        )
    manifests["datesplit"] = checked_manifest(
        ood / "manifest_test.json", expected_ood_hash, frozen["counts"]["final"],
    )
    if manifests["datesplit"]["chains"] != frozen["chains"]:
        raise ValueError("materialized date-split chains differ from the frozen list")

    public_chains = set(manifests["train"]["chains"]) | set(manifests["val"]["chains"])
    test_chains = set(manifests["test"]["chains"])
    ood_chains = set(manifests["datesplit"]["chains"])
    if public_chains & (test_chains | ood_chains):
        raise ValueError("held-out chains overlap the public training tree")
    if set(path.name for path in (public / "manifests").iterdir()) != {
        "train.json", "val.json",
    }:
        raise ValueError("unexpected manifest in the public training tree")
    checked_structures(public / "structures", public_chains)
    checked_structures(hidden / "structures", test_chains)
    checked_structures(ood / "structures", ood_chains)
    return {
        "counts": {name: len(manifest["chains"]) for name, manifest in manifests.items()},
        "manifest_sha256": {**primary["manifest_sha256"], "datesplit": expected_ood_hash},
        "public_hidden_chain_overlap": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--content-manifest", action="append", type=Path, default=[])
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    spec = json.loads(args.spec.read_text())
    frozen = json.loads(args.frozen.read_text())
    if frozen["manifest_sha256"] != spec["secondary_held_out"]["manifest_sha256"]:
        parser.error("date-split frozen list and ladder manifest pins disagree")
    if not args.verify_only:
        scripts = Path(__file__).resolve().parent
        subprocess.run([
            sys.executable, str(scripts / "prep_cath.py"),
            "--out", str(args.out / "cath"), "--workers", str(args.workers),
        ], check=True)
        subprocess.run([
            sys.executable, str(scripts / "prep_datesplit.py"),
            "--out", str(args.out / "datesplit"), "--workers", str(args.workers),
            "--replay", str(args.frozen),
        ], check=True)
    report = verify(args.out, spec, frozen)
    if args.content_manifest:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from download_data import verify_tree
        content = [json.loads(path.read_bytes()) for path in args.content_manifest]
        if len(content) != 2 or {item["group"] for item in content} != {"participant", "grader"}:
            raise ValueError("both visibility manifests are required")
        if len({item["accepted_image"] for item in content}) != 1:
            raise ValueError("content manifests name different accepted images")
        for item in content:
            verify_tree(item, args.out)
        if ((args.out / "accepted_evidence/ladder/datesplit_frozen.json").read_bytes()
                != args.frozen.read_bytes()):
            raise ValueError("staged frozen list differs from accepted evidence")
        if ((args.out / "accepted_evidence/contracts/inverse_folding.json").read_bytes()
                != Path("/build/contracts/inverse_folding.json").read_bytes()):
            raise ValueError("staged schema differs from accepted evidence")
        report["content_manifest_sha256"] = {
            item["group"]: hashlib.sha256(path.read_bytes()).hexdigest()
            for path, item in zip(args.content_manifest, content)
        }
    receipt = args.out / "data_build_manifest.json"
    report["accepted_data_receipt_sha256"] = (
        hashlib.sha256(receipt.read_bytes()).hexdigest() if receipt.is_file() else None
    )
    (args.out / "data_delivery_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
