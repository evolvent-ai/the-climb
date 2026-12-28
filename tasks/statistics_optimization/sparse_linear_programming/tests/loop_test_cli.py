#!/usr/bin/env python3
"""Return one coarse private-suite score for the current cuPDLPx source."""

from __future__ import annotations

import json
import math
import os
import sys
import time
import uuid
from pathlib import Path


TESTS = Path(__file__).resolve().parent
sys.path.insert(0, "/opt/task-tools")
sys.path.insert(0, str(TESTS))

from run_submission import build_and_evaluate  # noqa: E402
from runtime_evidence import require_h100  # noqa: E402


def main() -> int:
    evidence = Path("/var/lib/task/evaluations")
    evidence.mkdir(parents=True, exist_ok=True, mode=0o700)
    receipt_path = evidence / (str(time.time_ns()) + "-" + uuid.uuid4().hex + ".json")
    receipt = {"complete": False, "started_unix": time.time()}
    receipt_path.write_text(json.dumps(receipt) + "\n")
    try:
        receipt["physical_gpu"] = require_h100()
        report = build_and_evaluate(
            Path(os.environ.get("APP_DIR", "/app")),
            TESTS,
            progress_path=receipt_path.with_suffix(".progress.json"),
        )
        if report["complete"] is not True:
            raise ValueError("incomplete evaluation report")
        score = float(report["aggregate"]["overall"])
        if not math.isfinite(score):
            raise ValueError("non-finite score")
        receipt.update(report=report, complete=True)
    except TimeoutError as error:
        receipt["error_type"] = type(error).__name__
        print(json.dumps({"ok": False, "error": "evaluation_timeout"}))
        print(f"[loop-test] {type(error).__name__}", file=sys.stderr)
        return 1
    except Exception as error:  # noqa: BLE001 - feedback must stay coarse
        receipt["error_type"] = type(error).__name__
        print(json.dumps({"ok": False, "error": "evaluation_failed"}))
        print(f"[loop-test] {type(error).__name__}", file=sys.stderr)
        return 1
    finally:
        receipt["finished_unix"] = time.time()
        temporary = receipt_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        temporary.replace(receipt_path)
    print(json.dumps({"scores": {"optimization": max(0.0, min(1.0, score))}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
