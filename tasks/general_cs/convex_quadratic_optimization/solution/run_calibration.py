#!/usr/bin/env python3
"""Local multi-profile ladder calibration without exposing planted answers."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml


def _load(path: Path, name: str, *search_paths: Path):
    for search_path in reversed(search_paths):
        sys.path.insert(0, str(search_path))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise OSError(f"cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for _ in search_paths:
            sys.path.pop(0)


def _aggregate(rows: list[dict]) -> dict[str, float]:
    methods = rows[0]["methods"].keys()
    result = {}
    for method in methods:
        profile_means = []
        for profile in sorted({row["profile"] for row in rows}):
            values = [
                row["methods"][method]["score"]
                for row in rows
                if row["profile"] == profile
            ]
            profile_means.append(float(np.mean(values)))
        result[method] = 0.8 * float(np.mean(profile_means)) + 0.2 * min(profile_means)
    return result


def _summary(rows: list[dict]) -> dict[str, dict[str, dict[str, float]]]:
    result: dict[str, dict[str, dict[str, float]]] = {}
    for profile in sorted({row["profile"] for row in rows}):
        profile_rows = [row for row in rows if row["profile"] == profile]
        methods: dict[str, dict[str, float]] = {}
        for method in profile_rows[0]["methods"]:
            details = [row["methods"][method] for row in profile_rows]
            methods[method] = {
                "score": float(np.mean([detail["score"] for detail in details])),
                "targets_hit": float(
                    np.mean([detail["targets_hit"] for detail in details])
                ),
                "best_closure": float(
                    np.mean([detail.get("best_closure", 0.0) for detail in details])
                ),
                "first_checkpoint_s": float(
                    np.mean([detail["first_checkpoint_s"] for detail in details])
                ),
                "solver_elapsed_s": float(
                    np.mean([detail["solver_elapsed_s"] for detail in details])
                ),
            }
        result[profile] = methods
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--time-limit", type=float, default=120.0)
    parser.add_argument("--suite-seed", type=int, default=1729)
    parser.add_argument("--split", choices=("loop-test", "release"), default="loop-test")
    parser.add_argument("--profiles", default="J-A,J-B,J-C,J-D")
    parser.add_argument("--methods", default="baseline,L1,L2,L3")
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Print aggregate and per-profile means without full trajectories.",
    )
    args = parser.parse_args()
    root = args.task_root.resolve()
    tests = root / "tests"
    sys.path.insert(0, str(tests))
    import problem_core as problem
    import suite_generator
    from pipeline import step_3_scorer as scorer

    requested_methods = {
        value.strip() for value in args.methods.split(",") if value.strip()
    }
    requested_profiles = {
        value.strip() for value in args.profiles.split(",") if value.strip()
    }
    unknown_methods = requested_methods - {"baseline", "L1", "L2", "L3"}
    unknown_profiles = requested_profiles - set(problem.PROFILES)
    if unknown_methods or unknown_profiles:
        raise ValueError(
            f"unknown methods={sorted(unknown_methods)} profiles={sorted(unknown_profiles)}"
        )
    baseline = _load(
        root / "environment" / "solver.py",
        "qcqp_baseline",
        root / "environment",
    )
    references = {
        rung: _load(
            root / "solution" / rung / "solver.py",
            f"qcqp_{rung}",
            root / "solution" / rung,
            root / "solution",
        )
        for rung in ("L1", "L2", "L3")
        if rung in requested_methods
    }
    config = yaml.safe_load(
        (root / "environment" / "config.yaml").read_text(encoding="utf-8")
    )
    rows = []
    case_index = 0
    repetitions = suite_generator.SPLIT_REPETITIONS[args.split]
    for profile, case_spec in problem.PROFILES.items():
        if profile not in requested_profiles:
            continue
        for ordinal in range(1, repetitions + 1):
            case, reference = problem.build_case(
                case_spec,
                suite_generator._seed(
                    args.suite_seed, args.split, profile, ordinal, "coefficients"
                ),
                suite_generator._seed(
                    args.suite_seed, args.split, profile, ordinal, "planting"
                ),
            )
            methods = {
                **(
                    {
                        "baseline": lambda c, t, s, report: baseline.solve(
                            c, t, s, dict(config), report
                        )
                    }
                    if "baseline" in requested_methods
                    else {}
                ),
                **{
                    rung: (
                        lambda c, t, s, report, module=module: module.solve(
                            c, t, s, {}, report
                        )
                    )
                    for rung, module in references.items()
                },
            }
            method_rows = {}
            for name, solve in methods.items():
                checkpoints = []
                started = time.perf_counter()

                def report(point) -> None:
                    if len(checkpoints) >= problem.MAX_REPORTED_CHECKPOINTS:
                        raise RuntimeError("checkpoint limit exceeded")
                    checkpoints.append(
                        {
                            "kind": "checkpoint",
                            "elapsed_s": min(
                                time.perf_counter() - started, args.time_limit
                            ),
                            "solution": np.asarray(point, dtype=np.float64).copy(),
                        }
                    )

                point = solve(
                    case,
                    args.time_limit,
                    suite_generator.optimizer_seed(args.suite_seed, case_index),
                    report,
                )
                total_elapsed = time.perf_counter() - started
                checkpoints.append(
                    {
                        "kind": "final",
                        "elapsed_s": min(total_elapsed, args.time_limit),
                        "solution": np.asarray(point, dtype=np.float64).copy(),
                    }
                )
                detail = scorer.score_trajectory_data(
                    case,
                    reference,
                    {
                        "status": (
                            "ok"
                            if total_elapsed <= args.time_limit + 0.05
                            else "timeout"
                        ),
                        "checkpoints": checkpoints,
                    },
                    args.time_limit,
                )
                detail["first_checkpoint_s"] = float(checkpoints[0]["elapsed_s"])
                detail["solver_elapsed_s"] = total_elapsed
                method_rows[name] = detail
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            rows.append(
                {"profile": profile, "ordinal": ordinal, "methods": method_rows}
            )
            case_index += 1
            del case, reference
            gc.collect()
    result = {
        "split": args.split,
        "suite_seed": args.suite_seed,
        "time_limit_s": args.time_limit,
        "aggregate": _aggregate(rows),
        "profiles": _summary(rows),
    }
    if not args.summary_only:
        result["cases"] = rows
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
