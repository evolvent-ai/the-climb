#!/usr/bin/env python3
"""Fixed executable interface for budgeted OpenROAD flow tuning.

Official invocation:
    <captured-venv>/bin/python <captured-source>/interface.py --protocol-jsonl

FIXED: the grader restores this file before executing a stable source snapshot.
Edit OpenROAD-flow-scripts/tools/AutoTuner/src/autotuner/flow_tuner.py and helpers;
tune(config, evaluator) performs the search. config.yaml carries method choices.
The trusted parent executes every score-bearing EDA job and recomputes quality;
candidate reports, saved PPA, claimed counts and printed scores are ignored.
Local debugging uses dev_evaluate.py with the same public physical evaluator.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = APP_DIR / "config.yaml"
AUTOTUNER_SOURCE = APP_DIR / "OpenROAD-flow-scripts" / "tools" / "AutoTuner" / "src"
MAX_CONFIG_BYTES = 200_000
MAX_MESSAGE_BYTES = 65_536


def _reject_constant(value: str):
    raise ValueError(f"non-finite JSON value: {value}")


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _receive(stream) -> dict:
    raw = stream.readline(MAX_MESSAGE_BYTES + 1)
    if not raw or len(raw) > MAX_MESSAGE_BYTES or not raw.endswith(b"\n"):
        raise RuntimeError("evaluator protocol closed or exceeded its message cap")
    value = json.loads(raw, parse_constant=_reject_constant, object_pairs_hook=_unique_object)
    if not isinstance(value, dict):
        raise TypeError("evaluator message must be an object")
    return value


def load_config() -> dict:
    if not CONFIG_PATH.is_file() or CONFIG_PATH.stat().st_size > MAX_CONFIG_BYTES:
        raise ValueError("config.yaml is missing or exceeds its byte cap")
    import yaml

    config = yaml.safe_load(CONFIG_PATH.read_text())
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise TypeError("config.yaml must contain a mapping")
    return config


class Evaluator:
    """Per-run client: parameter requests out, measured evaluator feedback in."""

    def __init__(self, incoming, outgoing, start: dict):
        if start.get("op") != "start" or start.get("protocol") != 1:
            raise RuntimeError("unsupported evaluator protocol")
        self._incoming = incoming
        self._outgoing = outgoing
        self._request_id = 0
        self.domain = start["domain"]
        self.baseline = start["baseline"]
        self.seed = start["seed"]
        self.limits = start["limits"]
        self.workdir = Path("/output")
        self.source_dir = APP_DIR

    def _request(self, op: str, **fields) -> dict:
        request_id = self._request_id + 1
        message = {"op": op, "request_id": request_id, **fields}
        raw = json.dumps(message, allow_nan=False, separators=(",", ":")).encode() + b"\n"
        if len(raw) > MAX_MESSAGE_BYTES:
            raise ValueError("candidate request exceeds its message cap")
        # A failed write may have sent bytes, so commit before starting I/O.
        self._request_id = request_id
        self._outgoing.write(raw)
        self._outgoing.flush()
        response = _receive(self._incoming)
        if response.get("reply_to") != self._request_id:
            raise RuntimeError("evaluator response sequence mismatch")
        return response

    def evaluate(self, configs: list[dict], fidelity: str = "post_route") -> list[str]:
        """Admit 1..concurrency configs and return their job IDs.

        Same-fidelity duplicates reuse IDs. Return [] for the batch if time is
        exhausted or its new unique configs exceed remaining calls at this
        fidelity or free slots.
        """
        return self._request("evaluate", configs=configs, fidelity=fidelity)["job_ids"]

    def wait(self, job_ids: list[str] | None = None) -> list[dict]:
        """Wait for at least one selected completion; results may be a subset.

        Explicit IDs can re-deliver cached results. None selects undelivered
        jobs; with no selected jobs, return [] immediately.
        """
        return self._request("wait", job_ids=job_ids)["records"]

    def remaining(self) -> dict:
        """Return trusted remaining wall seconds, grt/post_route calls and queue slots."""
        return self._request("wait", job_ids=[])["remaining"]


def run() -> None:
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "/usr/bin:/bin")
    incoming = sys.stdin.buffer
    outgoing = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    try:
        evaluator = Evaluator(incoming, outgoing, _receive(incoming))
        config = load_config()
        sys.path.insert(0, str(AUTOTUNER_SOURCE))
        sys.path.insert(0, str(APP_DIR))
        # Candidate imports execute only inside the scored worker.
        implementation = importlib.import_module("autotuner.flow_tuner")
        implementation.tune(config, evaluator)
        evaluator._request("stop")
    finally:
        outgoing.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the submitted flow tuner.")
    parser.add_argument("--protocol-jsonl", action="store_true", required=True)
    parser.parse_args()
    try:
        run()
    except Exception as exc:
        print(f"tuner failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
