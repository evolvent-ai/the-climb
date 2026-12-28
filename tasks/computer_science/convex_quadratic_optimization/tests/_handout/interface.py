#!/usr/bin/env python3
"""Fixed streaming entrypoint for the editable QCQP solver.

The grader runs::

    /opt/conda/bin/python /app/interface.py --instance CASE.npz \
      --time-limit SECONDS --deadline-monotonic DEADLINE --seed SEED

and timestamps the framed checkpoints written to stdout. FIXED: loop-test and
final restore this file before execution, so edits cannot affect grading.
Editable: solver.py and config.yaml. The grader independently regenerates the
case, checks KKT residuals, and computes every target hit and score; candidate
logs and reported values are ignored. For public self-evaluation run
``python /app/evaluate.py --instance CASE.npz --time-limit 120``.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

APP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = APP_DIR / "config.yaml"
MAX_CONFIG_BYTES = 200_000
CHECKPOINT_PROTOCOL_MAGIC = b"QPAUC001"
MAX_REPORTED_CHECKPOINTS = 12


def load_config() -> dict[str, Any]:
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(f"missing submitted config: {CONFIG_PATH}")
    if CONFIG_PATH.stat().st_size > MAX_CONFIG_BYTES:
        raise ValueError(f"config.yaml exceeds {MAX_CONFIG_BYTES} bytes")
    import yaml

    with CONFIG_PATH.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise TypeError("config.yaml must contain a YAML mapping")
    return config


class CheckpointReporter:
    """Write bounded raw-float64 checkpoints to the grader-owned pipe."""

    def __init__(self, stream, dimension: int):
        self._stream = stream
        self._dimension = int(dimension)
        self._count = 0

    def _write(self, kind: bytes, point) -> None:
        import numpy as np

        vector = np.asarray(point, dtype=np.float64)
        if vector.shape != (self._dimension,) or not np.all(np.isfinite(vector)):
            raise ValueError("checkpoint must be one finite float64 vector")
        self._stream.write(kind)
        self._stream.write(np.asarray(vector, dtype="<f8").tobytes(order="C"))
        self._stream.flush()

    def __call__(self, point) -> None:
        if self._count >= MAX_REPORTED_CHECKPOINTS:
            raise RuntimeError("checkpoint limit exceeded")
        self._write(b"C", point)
        self._count += 1

    def finish(self, point) -> None:
        self._write(b"F", point)


def _load_fixed_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load fixed module {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instance", required=True)
    parser.add_argument("--time-limit", type=float, required=True)
    parser.add_argument("--deadline-monotonic", type=float)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    protocol_out = sys.stdout.buffer
    try:
        sys.path[:] = [
            entry for entry in sys.path
            if entry and Path(entry).resolve() != APP_DIR
        ]
        numpy_policy_path = APP_DIR / "numpy_policy.py"
        if numpy_policy_path.is_file():
            _load_fixed_module("numpy_policy", numpy_policy_path)
        problem = _load_fixed_module("problem", APP_DIR / "problem.py")

        deadline = (
            float(args.deadline_monotonic)
            if args.deadline_monotonic is not None
            else time.perf_counter() + float(args.time_limit)
        )
        case = problem.load_case(args.instance)
        config = load_config()
        import numpy  # noqa: F401 - bind trusted NumPy before exposing APP_DIR

        reporter = CheckpointReporter(protocol_out, int(case["dimension"]))
        protocol_out.write(CHECKPOINT_PROTOCOL_MAGIC)
        protocol_out.flush()
        sys.path.insert(0, str(APP_DIR))
        with contextlib.redirect_stdout(sys.stderr):
            from solver import solve

            remaining = max(0.0, deadline - time.perf_counter())
            point = solve(case, remaining, args.seed, config, reporter)
        reporter.finish(point)
        return 0
    except Exception as exc:
        print(f"solver failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
