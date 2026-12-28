#!/usr/bin/env python3
# ruff: noqa: E402
"""Run review roots or the fixed private release-panel calibration."""

from __future__ import annotations

import argparse
import hashlib
import json
import numbers
import os
import re
import shutil
import sys
import tempfile
from itertools import chain
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = HERE if (HERE / "hidden_generator.py").is_file() else HERE.parent / "tests"
sys.path.insert(0, str(TESTS))

import final_panel
import hidden_generator
import verify
from pipeline import step_2_runner, step_3_scorer


def _app(candidate: Path) -> tempfile.TemporaryDirectory:
    temp = tempfile.TemporaryDirectory(prefix="frontierstats_hdci_cal_")
    os.chmod(temp.name, 0o755)
    for source in (TESTS / "_handout").iterdir():
        if source.is_file():
            shutil.copy2(source, Path(temp.name) / source.name)
    shutil.copy2(candidate, Path(temp.name) / "candidate.py")
    return temp


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("review", "audit", "release"), default="review"
    )
    parser.add_argument("--reps", type=int, default=None)
    parser.add_argument(
        "--roots", "--seeds", dest="roots", default="1729,2718,31415,57721,65537"
    )
    parser.add_argument("--panel", type=Path, default=final_panel.DEFAULT_PANEL_PATH)
    parser.add_argument("--timeout", type=float, default=6300.0)
    parser.add_argument("--methods", default="baseline,L1,L2,L3")
    parser.add_argument("--image-digest", default="")
    args = parser.parse_args()
    if args.mode != "review" and re.fullmatch(
        r"ghcr\.io/[^@]+@sha256:[0-9a-f]{64}", args.image_digest
    ) is None:
        raise ValueError("formal calibration requires an immutable GHCR digest")
    if args.mode == "release":
        panel = final_panel.load_release_panel(args.panel.resolve())
        roots = (panel.derive_root("final"),)
        reps = args.reps or final_panel.REPS_PER_STRATUM
        if reps != final_panel.REPS_PER_STRATUM:
            raise ValueError("release calibration must use the complete fixed panel")
    elif args.mode == "audit":
        panel = None
        roots = tuple(int(value, 0) for value in args.roots.split(",") if value)
        reps = args.reps or final_panel.REPS_PER_STRATUM
        if reps != final_panel.REPS_PER_STRATUM:
            raise ValueError("audit calibration must use the complete panel")
    else:
        panel = None
        roots = tuple(int(value, 0) for value in args.roots.split(",") if value)
        reps = args.reps or 2
    if os.geteuid() != 0:
        os.environ.setdefault("TASK_UNSAFE_LOCAL_RUN", "1")
    bounds = json.loads(
        (TESTS / "calibration" / "reference_bounds.json").read_text(encoding="utf-8")
    )
    if args.mode != "review":
        verify._validate_reference_bounds(hidden_generator, bounds)
        verify._validate_reference_widths(hidden_generator, bounds)
    rows = []
    candidates = {
        "baseline": TESTS / "_handout" / "candidate.py",
        "L1": TESTS / "_solution" / "L1" / "candidate.py",
        "L2": TESTS / "_solution" / "L2" / "candidate.py",
        "L3": TESTS / "_solution" / "L3" / "candidate.py",
    }
    requested = {value for value in args.methods.split(",") if value}
    candidates = {key: value for key, value in candidates.items() if key in requested}
    for root in roots:
        row: dict[str, object] = {
            "root_seed": root,
            "root_fingerprint": hidden_generator.panel_fingerprint(root, "final"),
            "panel_fingerprint_sha256": (
                panel.fingerprint_sha256 if panel is not None else None
            ),
        }
        for name, candidate in candidates.items():
            app = _app(candidate)
            try:
                records = hidden_generator.iter_suite(root, reps)
                if args.mode != "review":
                    records = chain(final_panel.ordinary_suite(hidden_generator, root), hidden_generator.stability_suite(root))
                run = step_2_runner.run_suite(
                    app.name,
                    records,
                    args.timeout,
                    python_executable=sys.executable,
                )
                score = step_3_scorer.score_suite(
                    run.get("records", []),
                    run["outputs"],
                    run["elapsed_s"],
                    strict=args.mode != "review",
                    reference_bounds=bounds if args.mode != "review" else None,
                )
                scalars = {
                    key: round(float(value), 9)
                    for key, value in score.items()
                    if isinstance(value, numbers.Real) and not isinstance(value, bool)
                }
                row[name] = {
                    "candidate_compute_s": round(float(run["elapsed_s"]), 6),
                    "case_count": len(run.get("records", [])),
                    "evaluation_wall_s": round(
                        float(run.get("wall_elapsed_s", run["elapsed_s"])), 6
                    ),
                    "error": run.get("error"),
                    "failure_mode": score.get("failure_mode"),
                    "output_count": len(run.get("outputs", [])),
                    "peak_memory_mb": round(float(run.get("peak_memory_mb", 0.0)), 6),
                    "run_status": run.get("status"),
                    "scalars": scalars,
                    "source_sha256": _sha256(candidate),
                    "trusted_generator_s": round(
                        float(run.get("generator_elapsed_s", 0.0)), 6
                    ),
                }
            finally:
                app.cleanup()
        rows.append(row)
    report = {
        "image_digest": args.image_digest or None,
        "reference": {
            "bounds_sha256": _sha256(TESTS / "calibration" / "reference_bounds.json"),
            "generator_sha256": _sha256(TESTS / "hidden_generator.py"),
            "status": "frozen",
        },
        "rows": rows,
        "schema_version": 1,
        "strict": args.mode != "review",
    }
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
