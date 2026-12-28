#!/usr/bin/env python3
"""Run unsigned review or release-calibration measurements."""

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


def _app(name: str, candidate: Path) -> tempfile.TemporaryDirectory:
    temporary = tempfile.TemporaryDirectory(prefix="frontierstats_p7_cal_")
    os.chmod(temporary.name, 0o755)
    for source in (TESTS / "_handout").iterdir():
        if source.is_file():
            shutil.copy2(source, Path(temporary.name) / source.name)
    if name == "baseline":
        shutil.copy2(candidate, Path(temporary.name) / "candidate.py")
    else:
        sys.path.insert(0, str(TESTS / "_solution"))
        import reference_bundle
        reference_bundle.materialize_bundle(TESTS / "_solution", name, Path(temporary.name))
    return temporary


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("review", "audit", "release"), default="review"
    )
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--roots", default="1729,2718,31415,57721,65537")
    parser.add_argument("--timeout", type=float, default=5100.0)
    parser.add_argument("--methods", default="baseline,L1,L2,L3")
    parser.add_argument("--image-digest", default="")
    args = parser.parse_args()
    if args.mode != "review" and re.fullmatch(
        r"ghcr\.io/[^@]+@sha256:[0-9a-f]{64}", args.image_digest
    ) is None:
        raise ValueError("formal calibration requires an immutable GHCR digest")
    if args.mode == "review":
        os.environ.setdefault("TASK_UNSAFE_LOCAL_RUN", "1")
    sys.path.insert(0, str(TESTS))
    import final_panel
    import hidden_generator
    import verify
    from pipeline import step_2_runner, step_3_scorer

    bounds = json.loads(
        (TESTS / "calibration" / "reference_bounds.json").read_text(encoding="utf-8")
    )
    if args.mode != "review":
        verify._validate_reference_bounds(hidden_generator, bounds)
    if args.mode == "release":
        panel = final_panel.load_release_panel()
        roots = (panel.derive_root("final"),)
        reps = hidden_generator.FINAL_REPS_PER_STRATUM
    else:
        panel = None
        roots = tuple(int(value, 0) for value in args.roots.split(",") if value)
        reps = args.reps
    if args.mode == "audit":
        reps = hidden_generator.FINAL_REPS_PER_STRATUM
    candidates = {
        "baseline": TESTS / "_handout" / "candidate.py",
        "L1": TESTS / "_solution" / "L1" / "candidate.py",
        "L2": TESTS / "_solution" / "L2" / "candidate.py",
        "L3": TESTS / "_solution" / "L3" / "candidate.py",
    }
    requested = {value for value in args.methods.split(",") if value}
    rows = []
    for root in roots:
        row: dict[str, object] = {
            "panel_fingerprint_sha256": (
                panel.fingerprint_sha256 if panel is not None else None
            ),
            "root_fingerprint": hidden_generator.panel_fingerprint(root, "final"),
            "development_root": root if args.mode == "review" else None,
        }
        for name, candidate in candidates.items():
            if name not in requested:
                continue
            app = _app(name, candidate)
            try:
                records = hidden_generator.iter_suite(root, reps)
                if args.mode != "review":
                    records = chain(records, hidden_generator.stability_suite(root))
                run = step_2_runner.run_suite(
                    app.name,
                    records,
                    args.timeout,
                    python_executable=sys.executable,
                )
                score = step_3_scorer.score_suite(
                    run.get("records", []),
                    run.get("outputs", []),
                    run.get("elapsed_s", args.timeout),
                    strict=args.mode != "review",
                    reference_bounds=bounds if args.mode != "review" else None,
                )
                scalars = {
                    key: round(float(value), 9)
                    for key, value in score.items()
                    if isinstance(value, numbers.Real) and not isinstance(value, bool)
                }
                row[name] = {
                    "candidate_compute_s": round(float(run.get("elapsed_s", 0.0)), 6),
                    "case_count": len(run.get("records", [])),
                    "error": run.get("error"),
                    "evaluation_wall_s": round(
                        float(run.get("wall_elapsed_s", run.get("elapsed_s", 0.0))),
                        6,
                    ),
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
