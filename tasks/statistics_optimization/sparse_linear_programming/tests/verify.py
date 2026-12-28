#!/usr/bin/env python3
"""Fail-closed final verifier for source-only cuPDLPx submissions."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

TESTS = Path(os.environ.get("TESTS_DIR", Path(__file__).resolve().parent)).resolve()
sys.path.insert(0, "/opt/task-tools")
sys.path.insert(0, str(TESTS))
sys.path.insert(0, "/opt/task_infra")
from ladder_scoring import score_detail

from ladder_score import score_ladder  # noqa: E402
from rerun_references import ReferenceFailure, evaluate_with_references  # noqa: E402
from runtime_evidence import require_h100  # noqa: E402


def _write(log_dir: Path, detail: dict) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "reward.json").write_text(
        json.dumps({"reward": float(detail.get("reward", 0.0))}, indent=2) + "\n"
    )
    (log_dir / "reward_detail.json").write_text(
        json.dumps(score_detail(detail), indent=2, sort_keys=True) + "\n"
    )


def _fail(log_dir: Path, error: BaseException) -> None:
    print(f"FAIL: {type(error).__name__}: {error}", file=sys.stderr)
    _write(
        log_dir,
        {
            "reward": 0.0,
            "correctness": 0,
            "refs_available": 0,
            "reference_failed": int(isinstance(error, ReferenceFailure)),
            "l1_clear": 0,
            "l2_clear": 0,
            "l3_clear": 0,
            "metric": 0.0,
        },
    )


def main() -> int:
    log_dir = Path(os.environ.get("LOG_DIR", "/logs/verifier"))
    log_dir.mkdir(parents=True, exist_ok=True)
    _write(log_dir, {"reward": 0.0, "correctness": 0, "refs_available": 0})
    try:
        hardware = require_h100()
        (log_dir / "hardware.json").write_text(json.dumps(hardware, indent=2) + "\n")
        spec = json.loads((TESTS / "ladder/spec.json").read_text())
        report, references = evaluate_with_references(
            Path(os.environ.get("APP_DIR", "/app")), TESTS, spec, log_dir,
        )
        metric = float(report["aggregate"]["overall"])
        if not math.isfinite(metric) or not 0.0 <= metric <= 1.0:
            raise ValueError("aggregate metric is invalid")
        (log_dir / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        detail: dict = {
            **score_ladder(metric, references, tolerance=spec["tie_tolerance"],
                           horizon=spec["horizon"]["value"], gamma=spec["horizon"].get("gamma", 1.0)),
            "correctness": 1,
            "refs_available": 1,
            "reference_failed": 0,
            "metric": metric,
            "real_metric": float(report["aggregate"]["tracks"]["real"]),
            "fresh_metric": float(report["aggregate"]["tracks"]["fresh"]),
        }
        stats = report["benchmark_statistics"]["overall"][str(float(spec["targets"][0]))]
        detail["solved_count"] = int(stats["solved"])
        detail["sgm10"] = float(stats["sgm10_seconds"])
        _write(log_dir, detail)
    except Exception as error:  # noqa: BLE001 - final verifier is fail-closed
        _fail(log_dir, error)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
