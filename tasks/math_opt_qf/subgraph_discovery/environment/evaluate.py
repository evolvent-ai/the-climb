#!/usr/bin/env python3
"""Public deterministic development evaluator."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from metrics import score_suite
from protocol import drive_process
from simulator import iter_suite


def _run(records, timeout: float) -> dict:
    app = Path(__file__).resolve().parent
    env = dict(os.environ)
    env.update({"PYTHONPATH": str(app), "PYTHONDONTWRITEBYTECODE": "1"})
    proc = subprocess.Popen(
        [sys.executable, str(app / "interface.py")],
        cwd=app,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    return drive_process(proc, records, timeout)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026081107)
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()
    run = _run(iter_suite(args.seed, max(1, args.reps)), args.timeout)
    score = score_suite(
        run.get("records", []),
        run.get("outputs", []),
        run.get("elapsed_s", args.timeout),
        strict=False,
    )
    for key in sorted(score):
        print(f"{key}: {score[key]}")


if __name__ == "__main__":
    main()
