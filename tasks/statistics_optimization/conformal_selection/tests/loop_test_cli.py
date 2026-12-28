#!/usr/bin/env python3
"""Coarse feedback from a dedicated feedback panel disjoint from final evaluation."""

from __future__ import annotations

import json
import math
import os
import sys


_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TESTS_DIR)

from pathlib import Path
import time
import uuid
from evaluator import evaluate_candidate, atomic_json, TESTS


def _failure(audit: Path, started: float, exc: Exception, error: str) -> int:
    try:
        atomic_json(audit, {"status": "failed", "error_type": type(exc).__name__,
                            "wall_sec": time.monotonic() - started})
    except Exception as audit_exc:
        print(f"[loop-test audit] {type(audit_exc).__name__}", file=sys.stderr)
    print(f"[loop-test] {type(exc).__name__}", file=sys.stderr)
    print(json.dumps({"ok": False, "error": error}))
    return 1


def main() -> int:
    audit = TESTS / "private/loop-test" / (uuid.uuid4().hex + ".json")
    started = time.monotonic()
    try:
        result = evaluate_candidate(audit_path=str(audit), phase="feedback")
        score = result["score"]
        scores = {"official": round(score["metric"], 4),
                  "fdr_adequacy": score["validity"],
                  "discovery_power": round(score["power"], 4),
                  "execution_ok": 1.0}
        if not all(math.isfinite(value) for value in scores.values()):
            raise ValueError("non-finite evaluation metric")
    except TimeoutError as exc:
        return _failure(audit, started, exc, "evaluation_timeout")
    except Exception as exc:
        return _failure(audit, started, exc, "evaluation_failed")
    print(json.dumps({"scores": scores}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
