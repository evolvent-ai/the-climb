#!/usr/bin/env python3
"""Build the deterministic uniform simultaneous-validity contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
TESTS = TASK / "tests"
sys.path.insert(0, str(TESTS))

import hidden_generator  # noqa: E402
import metrics  # noqa: E402


def _strict_groups(spec: hidden_generator.Stratum) -> tuple[str, ...]:
    return hidden_generator.validity_groups(spec)


def _sample_sizes() -> dict[str, int]:
    per_family = hidden_generator.FINAL_NULL_REPS_PER_STRATUM
    sizes = {"pooled": len(hidden_generator.FORMAL_STRATA) * per_family}
    for spec in hidden_generator.FORMAL_STRATA:
        for group in _strict_groups(spec):
            sizes[group] = sizes.get(group, 0) + per_family
    return dict(sorted(sizes.items()))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=TESTS / "validity_reference.json"
    )
    args = parser.parse_args()
    sample_sizes = _sample_sizes()
    # Each group contributes the binomial grid and a one-sided DKW check.
    checks = len(sample_sizes) * (len(metrics.P_VALUE_GRID) + 1)
    allowances = {
        f"{group}@@{threshold:.3f}": metrics.closed_form_uniform_allowance(
            sample_sizes[group], threshold, checks
        )
        for group in sample_sizes
        for threshold in metrics.P_VALUE_GRID
    }
    payload = {
        "schema_version": 3,
        "contract": "bonferroni_binomial_superuniformity_screen",
        "formula": "k*=BinomPPF(1-alpha/M,n,q); delta=k*/n-q",
        "familywise_error": metrics.FAMILYWISE_ERROR,
        "p_value_grid": list(metrics.P_VALUE_GRID),
        "simultaneous_checks": checks,
        "validity_group_count": len(sample_sizes),
        "generator_revision_sha256": hashlib.sha256(
            (TESTS / "hidden_generator.py").read_bytes()
        ).hexdigest(),
        "sample_sizes": sample_sizes,
        "allowances": allowances,
    }
    encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.output.write_text(encoded, encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "groups_x_thresholds": len(allowances),
                "simultaneous_checks": checks,
                "allowance_min": min(allowances.values()),
                "allowance_max": max(allowances.values()),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
