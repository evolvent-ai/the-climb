#!/usr/bin/env python3
"""Generate frozen validity-reference bounds; release use requires the task image."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_distribution

HERE = Path(__file__).resolve().parent
IN_IMAGE = (HERE / "hidden_generator.py").is_file()
TASK = HERE if IN_IMAGE else HERE.parent
TESTS = HERE if IN_IMAGE else TASK / "tests"
GENERATOR_PATH = TESTS / "hidden_generator.py"
SUITE_GENERATOR_PATH = TESTS / "suite_generator.py"
REFERENCE_PATH = (
    HERE / "validity_reference" / "candidate.py"
    if IN_IMAGE
    else TASK / "solution" / "validity_reference" / "candidate.py"
)
CONFIDENCE_ERROR = 0.04
BASE_MONTE_CARLO_ALLOWANCE = 0.005


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _upper(events: list[int], checks: int) -> float:
    misses = int(sum(events))
    if misses >= len(events):
        return 1.0
    return float(
        beta_distribution.ppf(
            1.0 - CONFIDENCE_ERROR / checks,
            misses + 1,
            len(events) - misses,
        )
    )


def _reference_batch(arguments: tuple[str, int, int, int]) -> list[tuple[dict, dict]]:
    stratum, root_seed, start, reps = arguments
    generator = _load(GENERATOR_PATH, "frontierstats_hidden_reference_worker")
    method = _load(REFERENCE_PATH, "frontierstats_validity_reference_worker")
    rows = []
    for record in generator.iter_suite(
        root_seed, reps, strata=(stratum,), start=start, purpose="reference"
    ):
        output = method.solve(record["instance"], record["candidate_seed"], {})
        truth = {
            key: record["truth"][key]
            for key in ("stratum", "scale", "family_id", "signal_band", "target_values")
        }
        rows.append((truth, output))
    return rows


def reference_results(root_seed: int, reps: int, strata, workers: int, batch_size=144):
    batches = [
        (stratum, root_seed, start, min(batch_size, reps - start))
        for stratum in strata
        for start in range(0, reps, batch_size)
    ]
    if workers == 1:
        for arguments in batches:
            yield from _reference_batch(arguments)
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn")
        ) as pool:
            for rows in pool.map(_reference_batch, batches):
                yield from rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=None)
    roots = parser.add_mutually_exclusive_group(required=True)
    roots.add_argument("--root-seed", type=lambda value: int(value, 0))
    roots.add_argument("--panel-path", type=Path)
    parser.add_argument("--image-digest", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--output", type=Path, default=TESTS / "calibration" / "reference_bounds.json"
    )
    parser.add_argument(
        "--width-output",
        type=Path,
        default=TESTS / "private" / "reference_widths_v4.json",
    )
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        raise ValueError("reference calibration requires between one and eight workers")
    generator = _load(GENERATOR_PATH, "frontierstats_hidden_reference")
    if args.panel_path is not None:
        panel_loader = _load(TESTS / "final_panel.py", "hd_reference_panel")
        root_seed = panel_loader.load_release_panel(args.panel_path).derive_root(
            "reference"
        )
    else:
        root_seed = args.root_seed
    reps = args.reps or int(generator.REFERENCE_REPS_PER_STRATUM)
    if (
        reps < int(generator.REFERENCE_REPS_PER_STRATUM)
        or re.fullmatch(r"ghcr\.io/[^@]+@sha256:[0-9a-f]{64}", args.image_digest)
        is None
    ):
        raise ValueError(
            "release calibration does not satisfy the replicate or image contract"
        )
    family: dict[str, list[int]] = defaultdict(list)
    coordinate: dict[tuple[str, int], list[int]] = defaultdict(list)
    pooled_family: list[int] = []
    pooled_coordinate: dict[int, list[int]] = defaultdict(list)
    width_groups: dict[str, list[np.ndarray]] = defaultdict(list)
    for truth, output in reference_results(
        root_seed, reps, generator.STRATA, args.workers
    ):
        lower = np.asarray(output["lower"], dtype=float)
        upper = np.asarray(output["upper"], dtype=float)
        target = np.asarray(truth["target_values"], dtype=float)
        covered = (lower <= target) & (target <= upper)
        pooled_family.append(int(not np.all(covered)))
        for index, missed in enumerate(~covered):
            pooled_coordinate[index].append(int(missed))
        stratum = str(truth["stratum"])
        width_key = "|".join(
            (
                str(truth["family_id"]),
                str(truth["scale"]),
                str(truth["signal_band"]),
            )
        )
        width_groups[width_key].append(upper - lower)
        strata = [f"{stratum}:{truth.get('scale', 'unspecified')}"]
        family_id = str(truth.get("family_id", stratum))
        if family_id != stratum:
            strata.append(f"private-family:{family_id}")
        for gate_stratum in strata:
            family[gate_stratum].append(int(not np.all(covered)))
            for index, missed in enumerate(~covered):
                coordinate[(gate_stratum, index)].append(int(missed))

    expected_cases = len(generator.STRATA) * reps
    if len(pooled_family) != expected_cases:
        raise RuntimeError("reference calibration did not complete every dataset")
    checks = len(family) + 1 + len(coordinate) + len(pooled_coordinate)
    bounds = {
        f"familywise:{key}": _upper(values, checks) for key, values in family.items()
    }
    bounds["familywise:pooled"] = _upper(pooled_family, checks)
    bounds.update(
        {
            f"coordinate:{key}:{index}": _upper(values, checks)
            for (key, index), values in coordinate.items()
        }
    )
    bounds.update(
        {
            f"coordinate:pooled:{index}": _upper(values, checks)
            for index, values in pooled_coordinate.items()
        }
    )
    private_generator = os.environ.get("TASK_PRIVATE_GENERATOR_PATH")
    if not private_generator:
        raise RuntimeError(
            "release width calibration requires TASK_PRIVATE_GENERATOR_PATH"
        )
    private_generator_path = Path(private_generator).resolve()
    generator_sha256 = hashlib.sha256(private_generator_path.read_bytes()).hexdigest()
    expected_width_keys = (
        int(generator.HIDDEN_FAMILY_COUNT)
        * len(generator.SCALES)
        * len(generator.SIGNAL_BANDS)
    )
    if len(width_groups) != expected_width_keys:
        raise RuntimeError(
            "reference calibration did not cover every family/scale/signal cell"
        )
    frozen_widths = {
        key: np.median(np.stack(values), axis=0).astype(float).tolist()
        for key, values in sorted(width_groups.items())
    }
    width_payload = {
        "schema_version": 1,
        "panel_version": generator.PANEL_VERSION,
        "status": "frozen",
        "method": "debiased-lasso-bonferroni-v3",
        "source_sha256": hashlib.sha256(REFERENCE_PATH.read_bytes()).hexdigest(),
        "generator_sha256": generator_sha256,
        "root_fingerprint_sha256": hashlib.sha256(
            f"{generator.PANEL_VERSION}:reference:{root_seed:064x}".encode()
        ).hexdigest(),
        "image_digest": args.image_digest,
        "reps_per_stratum": reps,
        "calibration_workers": args.workers,
        "aggregation": "coordinatewise_median_by_private_family_scale_signal_band",
        "widths": frozen_widths,
    }
    args.width_output.parent.mkdir(parents=True, exist_ok=True)
    rendered_widths = json.dumps(width_payload, indent=2, sort_keys=True) + "\n"
    args.width_output.write_text(rendered_widths, encoding="utf-8")
    os.chmod(args.width_output, 0o600)
    width_sha256 = hashlib.sha256(rendered_widths.encode()).hexdigest()
    width_sha_path = args.width_output.with_suffix(args.width_output.suffix + ".sha256")
    width_sha_path.write_text(width_sha256 + "\n", encoding="ascii")
    os.chmod(width_sha_path, 0o600)

    payload = {
        "schema_version": 1,
        "panel_version": generator.PANEL_VERSION,
        "status": "frozen",
        "source": "frozen_reference_method",
        "root_fingerprint_sha256": hashlib.sha256(
            f"{generator.PANEL_VERSION}:reference:{root_seed:064x}".encode()
        ).hexdigest(),
        "reps_per_stratum": reps,
        "reference_reps_per_stratum": reps,
        "cases": expected_cases,
        "calibration_workers": args.workers,
        "strata": len(generator.STRATA),
        "checks": checks,
        "screen_confidence_error": 0.01,
        "final_confidence_error": CONFIDENCE_ERROR,
        "base_monte_carlo_allowance": BASE_MONTE_CARLO_ALLOWANCE,
        "tolerance_formula": "delta_0 + max(0, reference_upper_bound - alpha)",
        "method": "frozen_validity_reference",
        "source_sha256": hashlib.sha256(REFERENCE_PATH.read_bytes()).hexdigest(),
        "generator_loader_sha256": hashlib.sha256(
            GENERATOR_PATH.read_bytes()
        ).hexdigest(),
        "review_fixture_sha256": hashlib.sha256(
            SUITE_GENERATOR_PATH.read_bytes()
        ).hexdigest(),
        "private_generator_sha256": generator_sha256,
        "image_digest": args.image_digest,
        "reference_widths_sha256": width_sha256,
        "bounds": dict(sorted(bounds.items())),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "max_bound": max(bounds.values()),
                "checks": checks,
                "width_output": str(args.width_output),
                "reference_widths_sha256": width_sha256,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
