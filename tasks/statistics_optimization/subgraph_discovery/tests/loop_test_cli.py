#!/usr/bin/env python3
"""Coarse feedback from the complete shared fixed-panel evaluator."""

from __future__ import annotations

import json
import math
import os
import sys


def _reexec_venv() -> None:
    if os.environ.get("TASK_ORACLE_REEXEC") == "1":
        return
    executable = os.environ.get(
        "TASK_GRADER_PYTHON", "/opt/frontierstats-venv/bin/python"
    )
    if not os.path.exists(executable) or os.path.abspath(
        executable
    ) == os.path.abspath(sys.executable):
        return
    clean = {
        key: value
        for key, value in os.environ.items()
        if key not in ("PYTHONPATH", "PYTHONHOME")
    }
    clean["TASK_ORACLE_REEXEC"] = "1"
    os.execve(executable, [executable, "-I", os.path.abspath(__file__)], clean)


_reexec_venv()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from verify import evaluate_candidate  # noqa: E402


def main() -> int:
    try:
        result = evaluate_candidate()[2]
        scores = {
            "official": float(result["metric"]),
            "validity": float(result["validity"]),
            "localization": float(result["utility"]),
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
