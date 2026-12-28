#!/usr/bin/env python3
"""Fixed JSON-lines bridge between editable optimizer.py and the grader oracle.

The grader runs ``/app/.venv/bin/python /app/interface.py`` with no arguments
and exchanges one initialization object, counted query objects, observations,
and one result object over stdin/stdout. FIXED: loop-test and final restore this
file before execution, so edits cannot affect grading. Editable: optimizer.py
and config.yaml. The grader counts queries and recomputes every objective,
gradient, target hit, and score; candidate logs and reported values are ignored.

For public self-evaluation run ``python /app/evaluate.py INSTANCE.json``.
"""
from __future__ import annotations

import contextlib
import json
import resource
import sys
from pathlib import Path
from typing import Any

APP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = APP_DIR / "config.yaml"
MAX_CONFIG_BYTES = 200_000
ADDRESS_SPACE_BYTES = 8 * 1024**3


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


class PipeOracle:
    def __init__(self, protocol_out, budget: int, dimension: int):
        self._out = protocol_out
        self._budget = budget
        self._dimension = dimension
        self.calls = 0

    def query(self, x: Any) -> tuple[float, Any]:
        import numpy as np

        if self.calls >= self._budget:
            raise RuntimeError("oracle budget exhausted")
        candidate = np.asarray(x, dtype=np.float64)
        self._out.write(json.dumps({"type": "query", "x": candidate.tolist()}) + "\n")
        self._out.flush()
        reply_line = sys.stdin.readline()
        if not reply_line:
            raise RuntimeError("oracle disconnected")
        reply = json.loads(reply_line)
        self.calls += 1
        if reply.get("type") != "observation":
            raise RuntimeError(str(reply.get("error", "invalid oracle reply")))
        gradient = np.asarray(reply["gradient"], dtype=np.float64)
        if gradient.shape != (self._dimension,):
            raise RuntimeError("oracle returned an invalid gradient")
        return float(reply["value"]), gradient


def main() -> int:
    resource.setrlimit(resource.RLIMIT_AS, (ADDRESS_SPACE_BYTES, ADDRESS_SPACE_BYTES))
    import numpy as np

    sys.path.insert(0, str(APP_DIR))
    from optimizer import optimize

    protocol_out = sys.stdout
    init_line = sys.stdin.readline()
    if not init_line:
        return 2
    init = json.loads(init_line)
    dimension = int(init["dimension"])
    budget = int(init["budget"])
    bounds = [tuple(map(float, row)) for row in init["bounds"]]
    config = load_config()
    oracle = PipeOracle(protocol_out, budget, dimension)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = optimize(
                oracle,
                bounds,
                budget,
                int(init["optimizer_seed"]),
                config,
            )
        returned = np.asarray(result, dtype=np.float64)
        payload = returned.tolist() if returned.shape == (dimension,) else None
        protocol_out.write(json.dumps({"type": "result", "x": payload}) + "\n")
        protocol_out.flush()
        return 0
    except Exception as exc:
        print(f"optimizer failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        protocol_out.write(json.dumps({"type": "result", "x": None}) + "\n")
        protocol_out.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
