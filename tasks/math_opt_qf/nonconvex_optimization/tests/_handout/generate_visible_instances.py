#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from numpy_policy import enforce_numpy_policy

_NUMPY_RUNTIME = enforce_numpy_policy()

from landscapes import LANDSCAPE_FAMILIES, STRATA, make_instance  # noqa: E402


PUBLIC_CASES = {stratum: (11003 + 101 * index, 11017 + 101 * index) for index, stratum in enumerate(STRATA)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    case_index = 0
    for stratum, seeds in PUBLIC_CASES.items():
        for ordinal, seed in enumerate(seeds, start=1):
            dimension = STRATA[stratum].dimension
            stem = stratum.lower().replace("-", "_")
            name = f"rosenbrock_{stem}_{ordinal:02d}_d{dimension}.json"
            family = LANDSCAPE_FAMILIES[
                (case_index + case_index // 6) % len(LANDSCAPE_FAMILIES)
            ]
            case_index += 1
            instance = make_instance(
                seed,
                stratum=stratum,
                instance_id=f"visible-{stratum.lower()}-{ordinal:02d}",
                family=family,
            )
            (output / name).write_text(json.dumps(instance), encoding="utf-8")
            records.append(
                {
                    "name": name,
                    "stratum": stratum,
                    "dimension": dimension,
                    "family": family,
                }
            )
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 5,
                "instances": records,
                "numpy_policy": _NUMPY_RUNTIME["policy"],
                "float64_ufunc_dispatch": _NUMPY_RUNTIME["float64_ufunc_dispatch"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(_NUMPY_RUNTIME, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
