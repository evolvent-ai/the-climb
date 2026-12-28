#!/usr/bin/env python3
"""Feedback channel: rescores the submitted checkpoint on the evaluation pool."""
from pathlib import Path
import json
import sys

GRADER = Path(__file__).resolve().parent
sys.path.insert(0, str(GRADER))

from common import EvaluationError
from pipeline.workflow import evaluate


def main() -> int:
    try:
        result = evaluate(Path("/app"), mode="loop-test", grader_dir=GRADER)
        print(json.dumps({"scores": result["metrics"]}, allow_nan=False))
        return 0
    except EvaluationError as exc:
        print(f"[ionizable_tp] {exc.code}", file=sys.stderr)
    except Exception:
        print("[ionizable_tp] scoring_error", file=sys.stderr)
    # No scores on failure: the shared service returns oracle_no_output.
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
