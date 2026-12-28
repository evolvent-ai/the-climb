#!/usr/bin/env python3
"""Coarse feedback from the complete fixed feedback panel."""

from __future__ import annotations

import json
import math
import os
import sys
import uuid
from pathlib import Path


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

from evaluator import evaluate_candidate  # noqa: E402


def main() -> int:
    audit_path = Path(_TESTS_DIR) / "private/loop-test" / (uuid.uuid4().hex + ".json")
    try:
        app_dir = os.environ.get("APP_DIR", "/app")
        receipt = evaluate_candidate(
            app_dir,
            os.path.join(app_dir, ".venv/bin/python"),
            receipt_path=audit_path,
            phase="feedback",
        )
        result = receipt["score"]
        scores = {
            "official": round(float(result["metric"]), 4),
            "validity": float(result["validity"]),
            "power": round(float(result["mean_power"]), 4),
            "execution_ok": float(result["correctness"]),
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
