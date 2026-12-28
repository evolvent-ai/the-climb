#!/usr/bin/env python3
"""Optional public-data experiment script; all numerical helpers are importable."""
from __future__ import annotations

from scientific_domains import scientific_domain
import argparse
import fnmatch
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools"))
from evaluator import evaluate_attempt
from lp_cases import case_algorithm_seed, fresh_lp, real_lp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=ROOT / "data/public/suite.json")
    parser.add_argument("--case", default="*", help="shell-style pattern matching a public case name")
    parser.add_argument("--target", type=float, nargs="+", default=[1e-6])
    parser.add_argument("--cap", type=float, help="override the public experiment's per-target cap")
    parser.add_argument("--binary", type=Path, default=ROOT / "bin/cupdlpx_candidate")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--list", action="store_true", help="list the available cases without solving")
    args = parser.parse_args()
    suite = json.loads(args.suite.read_text())
    selected = [(track, case) for track in ("fresh", "real") for case in suite[track]
                if fnmatch.fnmatchcase(case["name"], args.case)]
    if not selected:
        parser.error("no public cases match --case")
    if args.list:
        print("\n".join(case["name"] for _, case in selected))
        return
    if args.build:
        subprocess.run([sys.executable, str(ROOT / "build_candidate.py"),
                        "--output", str(args.binary)], check=True)
    records = []
    for track, case in selected:
        instance, fingerprint = (fresh_lp if track == "fresh" else real_lp)(case)
        base_seed = case_algorithm_seed(suite["algorithm_seed_base"], fingerprint)
        for target in args.target:
            seed = int.from_bytes(hashlib.blake2b(
                f"{base_seed}:{target:.0e}".encode(), digest_size=8,
                person=scientific_domain("target_seed"),
            ).digest(), "big")
            attempt = evaluate_attempt(
                args.binary, instance, target=target,
                wall_cap_seconds=args.cap if args.cap is not None else case["target_cap_seconds"],
                algorithm_seed=seed,
                drop_privileges=False,
            ).to_dict()
            record = {"name": case["name"], "profile": case["profile"],
                      "shape": instance.matrix.shape, "nnz": int(instance.matrix.nnz),
                      "instance_sha256": fingerprint, **attempt}
            records.append(record)
            print(json.dumps(record, allow_nan=False), flush=True)
            if args.output is not None:
                args.output.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
