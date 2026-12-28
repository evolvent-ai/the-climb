#!/usr/bin/env python3
"""Opt-in public hard-limit feedback for Linear Attention and Speculative Decoding.

Keep the shared daemon's execution, control and budget paths unchanged. Only
the two tasks selecting this entrypoint consume explicit null-score rejections.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import sys

# Import the protected sibling runtime, independently of the working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loop_test_server import LoopTestDaemon as _BaseDaemon


PUBLIC_REJECTION_CODES = {
    "linear_attention": frozenset({
        "backbone_config", "backbone_hash", "budget", "causality", "infer_wall",
        "n_layer", "params", "state_contract", "step_time", "train_wall",
    }),
    "speculative_decoding": frozenset({
        "budget", "eval_wall", "frozen_hash", "params", "shape_contract", "step_time",
    }),
}.get(os.environ.get("TASK_PUBLIC_REJECTION_TASK"), frozenset())


class _PublicRejection(Exception):
    """A code selected from the task's finite public contract."""


class PublicRejectionDaemon(_BaseDaemon):
    @staticmethod
    def _parse_coarse(out: bytes) -> dict | None:
        """Keep the last finite score map or explicit public null-score rejection."""
        result = None
        for line in out.decode("utf-8", "replace").splitlines():
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except (ValueError, json.JSONDecodeError):
                continue
            record = _BaseDaemon._feedback_record(obj)
            if record is not None:
                result = record
                continue
            if not isinstance(obj, dict) or not isinstance(obj.get("scores"), dict):
                continue
            raw_scores = obj["scores"]
            if raw_scores and all(value is None for value in raw_scores.values()):
                reason = obj.get("reason")
                if isinstance(reason, str) and reason in PUBLIC_REJECTION_CODES:
                    result = {"error": reason}
        if result is not None and "error" in result:
            raise _PublicRejection(result["error"])
        return result

    def _execute_oracle(self, observation) -> dict:
        # The inherited executor checks timeout and cancellation before parsing.
        # This signal originates only in the protected parser above.
        try:
            return super()._execute_oracle(observation)
        except _PublicRejection as rejection:
            return {"ok": False, "error": rejection.args[0]}


def main() -> int:
    daemon = PublicRejectionDaemon()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    daemon.serve()
    return 0


if __name__ == "__main__":
    sys.exit(main())
