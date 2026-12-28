#!/usr/bin/env python3
"""Coarse black-box feedback over fresh hidden CIT simulations."""

from __future__ import annotations

import json
import math
import os
import secrets
import sys


def _reexec_venv() -> None:
    if os.environ.get("TASK_ORACLE_REEXEC") == "1":
        return
    executable = os.environ.get(
        "TASK_GRADER_PYTHON", "/opt/frontierstats-venv/bin/python"
    )
    if not os.path.exists(executable) or os.path.realpath(
        executable
    ) == os.path.realpath(sys.executable):
        return
    clean = {
        key: value
        for key, value in os.environ.items()
        if key not in ("PYTHONPATH", "PYTHONHOME")
    }
    clean["TASK_ORACLE_REEXEC"] = "1"
    os.execve(executable, [executable, "-I", os.path.abspath(__file__)], clean)


_reexec_venv()
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TESTS_DIR)

import hidden_generator as generator  # noqa: E402
from pipeline import step_1_submission as submission  # noqa: E402
from pipeline import step_2_runner as runner  # noqa: E402
from pipeline import step_3_scorer as scorer  # noqa: E402


def main() -> int:
    try:
        app_dir = submission.restore_fixed_files(
            os.environ.get("APP_DIR", "/app"), _TESTS_DIR
        )
        records = generator.loop_test_suite(secrets.randbits(63))
        run = runner.run_suite(
            app_dir,
            records,
            float(os.environ.get("LOOP_TEST_WALL_SEC", "300")),
        )
        if run.get("status") != "ok":
            raise RuntimeError(f"evaluation runner failed: {run.get('status')}")
        result = scorer.score_suite(
            records, run["outputs"], run["elapsed_s"], strict=False
        )
        if int(result.get("correctness", 0)) != 1:
            scores = {"official": 0.0, "validity": 0.0, "power": 0.0}
        else:
            scores = {
                "official": float(result["metric"]),
                "validity": float(result["validity"]),
                "power": float(result["mean_power"]),
            }
        if not all(math.isfinite(value) for value in scores.values()):
            raise ValueError("non-finite evaluation metric")
    except TimeoutError as exc:
        print(f"[loop-test] {type(exc).__name__}", file=sys.stderr)
        print(json.dumps({"ok": False, "error": "evaluation_timeout"}))
        return 1
    except Exception as exc:
        print(f"[loop-test] {type(exc).__name__}", file=sys.stderr)
        print(json.dumps({"ok": False, "error": "evaluation_failed"}))
        return 1
    print(json.dumps({"scores": scores}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
