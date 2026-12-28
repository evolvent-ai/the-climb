#!/usr/bin/env python3
"""Deterministic public development evaluator using the production RPC path."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  NUMEXPR_NUM_THREADS="1", OPENBLAS_CORETYPE="Haswell",
                  NPY_DISABLE_CPU_FEATURES="AVX512F,AVX2,FMA3")

from metrics import score_suite
from protocol import drive_process
from simulator import build_suite


def run_public(records: list[dict], timeout: float) -> dict:
    app = Path(__file__).resolve().parent
    with tempfile.TemporaryFile() as stderr:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", str(app / "interface.py")],
            cwd=app,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
        )
        return drive_process(proc, records, timeout)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reps", type=int, default=8, help="independent datasets per public stratum"
    )
    parser.add_argument("--seed", type=int, default=2026081103)
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()
    records = build_suite(args.seed, args.reps)
    run = run_public(records, args.timeout)
    result = score_suite(
        run.get("records", []),
        run.get("outputs", []),
        run.get("elapsed_s", args.timeout),
    )
    result["elapsed_s"] = float(run.get("elapsed_s", 0.0))
    result["cases"] = len(records)
    import json
    result.pop("rows", None)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
