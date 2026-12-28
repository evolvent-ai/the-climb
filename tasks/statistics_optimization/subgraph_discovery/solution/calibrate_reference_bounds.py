#!/usr/bin/env python3
"""Validate the fixed nominal policy; independent audits never change its limits.

The historical command name is retained for release tooling. Full statistical
confirmation is performed by run_calibration.py --mode audit or the common
candidate evaluator on separately provisioned, untouched panels.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tests", type=Path, default=Path(__file__).resolve().parents[1] / "tests")
    args = parser.parse_args()
    tests = args.tests.resolve()
    sys.path.insert(0, str(tests))
    import production_generator
    import verify

    path = tests / "calibration/reference_bounds.json"
    policy = json.loads(path.read_text())
    verify._validate_reference_bounds(production_generator, policy)
    print(json.dumps({"policy_valid": True, "evidence_type": "static_nominal_policy_validation",
                      "independent_confirmation_completed": False,
                      "policy_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
