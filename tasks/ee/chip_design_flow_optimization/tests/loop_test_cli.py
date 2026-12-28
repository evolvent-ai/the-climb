#!/usr/bin/env python3
"""Feedback entry: runs score_submission on the public feedback profile, coarse numeric output only."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
import traceback
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))

from pipeline.step_3_scorer import SCORE_KEYS, score_submission


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    try:
        result = score_submission(Path("/app"), TESTS_DIR, profile="feedback")
        receipts = TESTS_DIR / "run_receipts"
        receipts.mkdir(mode=0o700, exist_ok=True)
        with (receipts / f"loop-test-{time.time_ns()}.json").open("x") as handle:
            json.dump(result, handle, allow_nan=False)
        scores = result["scores"]
        if (set(scores) != set(SCORE_KEYS)
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       for value in scores.values())):
            raise ValueError("incomplete or nonfinite feedback metrics")
        search = result["search"]
        if (search.get("trusted_setup_error") or search.get("runtime_identity_error")
                or any(record.get("status") == "evaluator_error"
                       for record in search["records"])):
            raise RuntimeError("trusted physical evaluation failed")
        if scores["wall_sec"] > 7200:
            raise TimeoutError("end-to-end evaluation wall exceeded")
    except (TimeoutError, subprocess.TimeoutExpired):
        traceback.print_exc(file=sys.stderr)
        print(json.dumps({"ok": False, "error": "evaluation_timeout"}))
        return 1
    except Exception:
        traceback.print_exc(file=sys.stderr)
        print(json.dumps({"ok": False, "error": "evaluation_failed"}))
        return 1
    print(json.dumps({"scores": scores}, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
