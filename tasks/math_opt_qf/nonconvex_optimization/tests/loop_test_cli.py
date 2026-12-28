#!/usr/bin/env python3
"""Run the complete fixed feedback-panel evaluation; report only the metric."""

from __future__ import annotations
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from verify import evaluate_candidate


def main() -> int:
    try:
        value = float(evaluate_candidate(phase="feedback")[1])
        if not math.isfinite(value):
            raise ValueError("non-finite evaluation metric")
    except TimeoutError as exc:
        print(f"[loop-test] {type(exc).__name__}", file=sys.stderr)
        print(json.dumps({"ok": False, "error": "evaluation_timeout"}))
        return 1
    except Exception as exc:
        print(f"[loop-test] {type(exc).__name__}", file=sys.stderr)
        print(json.dumps({"ok": False, "error": "evaluation_failed"}))
        return 1
    print(json.dumps({"scores": {"optimization": round(max(0.0, min(1.0, value)), 6)}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
