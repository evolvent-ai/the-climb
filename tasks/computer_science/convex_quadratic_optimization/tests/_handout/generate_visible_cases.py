#!/usr/bin/env python3
"""Build two reproducible public development cases from every QCQP profile."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

from problem import PROFILES, build_case, save_case

PUBLIC_SEEDS = {
    "J-A": ((7_319_421, 3_817_004_913), (17_319_443, 13_817_004_919)),
    "J-B": ((8_410_337, 4_901_221_017), (18_410_349, 14_901_221_029)),
    "J-C": ((9_520_471, 5_017_339_029), (19_520_479, 15_017_339_041)),
    "J-E": ((51_007, 91_009), (51_019, 91_021)),
    "J-F": ((61_003, 101_009), (61_019, 101_021)),
    "RAPDB-DENSE-INTERIOR": ((31_003, 71_003), (31_019, 71_009)),
    "RAPDB-DENSE-BOUND": ((41_003, 81_007), (41_011, 81_019)),
    "J-D": ((10_630_579, 6_127_441_137), (20_630_599, 16_127_441_151)),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for profile, spec in PROFILES.items():
        for ordinal, (coefficient_seed, planting_seed) in enumerate(
            PUBLIC_SEEDS[profile], start=1
        ):
            case, _ = build_case(spec, coefficient_seed, planting_seed)
            name = f"qcqp_{profile.lower().replace('-', '_')}_{ordinal:02d}.npz"
            save_case(args.output_dir / name, case)
            records.append(
                {
                    "name": name,
                    "profile": profile,
                    "ordinal": ordinal,
                    "dimension": spec.dimension,
                    "num_constraints": spec.num_constraints,
                    "rank": spec.rank,
                }
            )
            del case
            gc.collect()
    (args.output_dir / "manifest.json").write_text(
        json.dumps({"schema_version": 4, "cases": records}, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
