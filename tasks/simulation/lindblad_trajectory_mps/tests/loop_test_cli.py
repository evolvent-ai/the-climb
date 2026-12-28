#!/usr/bin/env python3
"""loop-test backend: one coarse feedback line per call.

Every call runs the FULL six-case hidden panel on the fixed ``HT`` seed label
(never ``PF``, which the verifier alone uses) against the agent's current
policy, and prints exactly::

    {"scores": {"valid": 1|0, "error_band": 0..7, "runtime_bucket": 0|1|2,
                "failure_code": 0..7}}

``error_band`` is the ordinal band of E, LOWER is better. The eight band edges
live in ``tests/ladder/spec.json#error_bands`` and are cut to this panel's
measured error range rather than to decades, so the bands actually resolve the
ladder. ``runtime_bucket`` is 0 below 60% of the wall, 1 below 85%, 2 above.
On failure ``valid`` is 0 and ``failure_code`` names the category
(1 interface, 2 nonfinite, 3 physical_range, 4 method_budget, 5 timeout,
6 oom, 7 runtime); ``error_band`` is then the worst band.

Nothing else is returned: no exact E, no group or case score, no per-observable
or per-time residual, no reference distance, no rank/trajectory diagnostic, no
seed and no trace. Three bits of error information per call against a fixed
hidden panel is the whole feedback channel.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TESTS_DIR)


def _sanitize_env() -> None:
    """Drop inherited knobs so an agent-set variable cannot widen the boundary."""
    if os.environ.get("TASK_INTERNAL_ALLOW_LOOP_TEST_DEBUG_SUBSET", "0") != "1":
        for var in ("TASK_DEBUG_ALLOW_SUBSET", "TASK_HOLDOUT_TASKS",
                    "TEST_HOLDOUT_TASKS", "VERIFY_HOLDOUT_TASKS",
                    "TASK_EVAL_LIMIT", "TEST_EVAL_LIMIT", "VERIFY_EVAL_LIMIT"):
            os.environ.pop(var, None)
    for var in ("FIXED_FILES_JSON", "HANDOUT_DIR",
                "TASK_INTERNAL_FIXED_FILES_JSON", "TASK_INTERNAL_HANDOUT_DIR"):
        os.environ.pop(var, None)
    # The broker importlib-loads $TASK_INFRA_DIR/candidate_exec.py and runs it as
    # root; pin it to the baked /opt/task_infra rather than trusting inherited env.
    os.environ.pop("TASK_INFRA_DIR", None)


_sanitize_env()

from pipeline import step_1_submission as submission  # noqa: E402
from pipeline import step_2_runner as runner  # noqa: E402
from pipeline import step_3_scorer as scorer  # noqa: E402
import holdout  # noqa: E402

LOOP_TEST_LABEL = "HT"
WORST_BAND = scorer.N_BANDS - 1


def _emit(valid: int, band: int, bucket: int, code: int) -> int:
    print(json.dumps({"scores": {"valid": int(valid), "error_band": int(band),
                                 "runtime_bucket": int(bucket),
                                 "failure_code": int(code)}}))
    return 0


def _failure(code: str) -> int:
    print(json.dumps({"ok": False, "error": code}))
    return 1


def main() -> int:
    tests_dir = os.environ.get("TESTS_DIR", _TESTS_DIR)
    try:
        app_dir = submission.restore_fixed_files(os.environ.get("APP_DIR", "/app"),
                                                 tests_dir)
    except Exception as exc:  # noqa: BLE001 — coarse feedback, never surface detail
        print(f"[loop-test] fixed-file restore failed: {type(exc).__name__}",
              file=sys.stderr)
        return _failure("evaluation_failed")

    try:
        with open(os.path.join(tests_dir, "ladder", "spec.json")) as fh:
            cfg = json.load(fh)
    except Exception:  # noqa: BLE001
        return _failure("evaluation_failed")
    wall = float(os.environ.get("TIME_LIMIT_SEC", cfg.get("panel_wall_sec", 900)))

    try:
        cases = holdout.feedback_cases()
        references = holdout.feedback_reference(tests_dir)
        handout = submission.default_handout_dir(tests_dir)
        result = runner.run_panel(handout, app_dir, cases, label=LOOP_TEST_LABEL,
                                  wall_sec=wall)
        if result.get("infrastructure_error"):
            return _failure("evaluation_failed")
        scored = scorer.score_panel(result, references, cases)
    except scorer.Invalid as exc:
        print(f"[loop-test] invalid: {exc.category}", file=sys.stderr)
        return _emit(0, WORST_BAND, 2, scorer.failure_code(exc.category))
    except (subprocess.TimeoutExpired, TimeoutError):
        return _failure("evaluation_timeout")
    except Exception as exc:  # noqa: BLE001
        print(f"[loop-test] scoring failed: {type(exc).__name__}", file=sys.stderr)
        return _failure("evaluation_failed")

    wall_used = float(scored.get("wall_sec", 0.0))
    if wall_used > wall:
        return _emit(0, WORST_BAND, 2, scorer.failure_code("timeout"))
    return _emit(1, scorer.error_band(float(scored["E"]), cfg.get("error_bands")),
                 scorer.runtime_bucket(wall_used, wall), 0)


if __name__ == "__main__":
    sys.exit(main())
