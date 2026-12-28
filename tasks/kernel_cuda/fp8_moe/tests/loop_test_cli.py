#!/opt/fib-venv/bin/python
"""loop-test: the candidate, stress and memo-gate runs of the final pipeline, reported as coarse group speedups."""
from __future__ import annotations

import argparse
import json
import math
import os
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))


def _failure_code(error: BaseException) -> str:
    # The runner preserves typed subprocess deadlines as explicit causes.
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, (TimeoutError, subprocess.TimeoutExpired)):
            return "evaluation_timeout"
        error = error.__cause__
    return "evaluation_failed"


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    from pipeline import step_1_submission as submission
    from pipeline import step_2_runner as runner
    from pipeline import step_3_scorer as scorer

    app_dir = Path(os.environ.get("APP_DIR", "/app"))
    # Packing failures are the task's existing candidate-failure zero contract.
    try:
        candidate = submission.prepare(app_dir)
    except Exception as exc:
        print(f"loop-test: candidate capture failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(json.dumps({"scores": dict(scorer.ZERO_SCORES)}, separators=(",", ":")))
        return 0
    scores = dict(scorer.ZERO_SCORES)
    try:
        with tempfile.TemporaryDirectory(prefix="task_loop_test_") as scratch:
            result = runner.run(candidate, seed=secrets.randbits(63), include_references=False, traces_dir=Path(scratch))
        rows = scorer.latencies(result["candidate_traces"])
        baseline = rows.get(scorer.BASELINE, {})
        for workload in result["workloads"]:
            latency = baseline.get(workload.workload.uuid)
            if type(latency) not in (int, float) or not math.isfinite(latency) or latency <= 0:
                raise ValueError("missing or invalid trusted baseline latency")
        scores = scorer.grouped(rows, candidate.name, result["workloads"])
        if not any(trace.solution == candidate.name
                   and trace.workload.uuid == runner.fixed_set.STRESS_UUID
                   for trace in result["stress_traces"]):
            raise ValueError("missing candidate edge-case result")
        if not scorer.all_passed(result["stress_traces"], candidate.name):
            scores = dict(scorer.ZERO_SCORES)
        expected = {workload.workload.uuid for workload in result["workloads"]}
        if scores["correctness"] and set(result["memo"]) != expected:
            raise ValueError("incomplete candidate rewrite checks")
        if any(verdict["stale"] for verdict in result["memo"].values()):
            scores = dict(scorer.ZERO_SCORES)
        if (set(scores) != set(scorer.ZERO_SCORES)
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       for value in scores.values())):
            raise ValueError("incomplete or nonfinite feedback metrics")
    except Exception as exc:
        print(f"loop-test: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(json.dumps({"ok": False, "error": _failure_code(exc)}))
        return 1
    # Four decimals: at this task's score scale two would hide sub-percent moves; group means leak nothing per case.
    rounded = {
        key: int(value) if key == "correctness" else round(max(0.0, min(1e6, float(value))), 4)
        for key, value in scores.items()
    }
    print(json.dumps({"scores": rounded}, separators=(",", ":"), allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
