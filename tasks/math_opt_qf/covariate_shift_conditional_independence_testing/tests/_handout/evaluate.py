#!/usr/bin/env python3
"""Public deterministic development evaluator."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from metrics import score_suite
from simulator import build_suite


def _run_isolated(records: list[dict], timeout: float) -> tuple[list[dict], float]:
    app = Path(__file__).resolve().parent
    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="frontierstats_public_") as scratch:
            request_path = Path(scratch) / "requests.jsonl"
            response_path = Path(scratch) / "responses.jsonl"
            with request_path.open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(
                        json.dumps(
                            {
                                "instance": record["instance"],
                                "seed": int(record["candidate_seed"]),
                                "generator_seed": int(record["generator_seed"]),
                            },
                            separators=(",", ":"),
                            allow_nan=False,
                        )
                        + "\n"
                    )
            completed = subprocess.run(
                [
                    sys.executable,
                    str(app / "interface.py"),
                    "--input",
                    str(request_path),
                    "--output",
                    str(response_path),
                ],
                cwd=app,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=max(float(timeout), 0.1),
            )
            if completed.returncode != 0 or not response_path.is_file():
                return [], time.monotonic() - started
            outputs = [
                json.loads(line)
                for line in response_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if len(outputs) != len(records) or not all(
                isinstance(output, dict) for output in outputs
            ):
                outputs = []
            return outputs, time.monotonic() - started
    except (OSError, subprocess.SubprocessError, ValueError, json.JSONDecodeError):
        return [], time.monotonic() - started


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026072701)
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()
    records = build_suite(args.seed, max(2, args.reps))
    outputs, elapsed = _run_isolated(records, args.timeout)
    score = score_suite(records, outputs, elapsed, strict=False)
    for key in sorted(score):
        print(f"{key}: {score[key]}")


if __name__ == "__main__":
    main()
