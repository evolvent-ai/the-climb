#!/usr/bin/env python3
"""Run and timestamp the fixed interface on one public QCQP case."""
from __future__ import annotations

import argparse
import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path

from problem import (
    CHECKPOINT_PROTOCOL_MAGIC,
    MAX_REPORTED_CHECKPOINTS,
    evaluate_point,
    load_case,
)

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instance", default="/app/data/qcqp_j_a_01.npz")
    parser.add_argument("--time-limit", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    case = load_case(args.instance)
    dimension = int(case["dimension"])
    frame_size = 1 + 8 * dimension
    byte_limit = len(CHECKPOINT_PROTOCOL_MAGIC) + (
        MAX_REPORTED_CHECKPOINTS + 1
    ) * frame_size
    started = time.perf_counter()
    deadline = started + float(args.time_limit)
    interface = Path(__file__).resolve().parent / "interface.py"
    process = subprocess.Popen(
        [
            sys.executable,
            "-I",
            str(interface),
            "--instance",
            str(Path(args.instance).resolve()),
            "--time-limit",
            str(float(args.time_limit)),
            "--deadline-monotonic",
            str(deadline),
            "--seed",
            str(int(args.seed)),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=None,
    )
    pending = bytearray()
    total = 0
    ready_at: float | None = None
    final_seen = False
    checkpoints: list[dict] = []
    try:
        assert process.stdout is not None
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError("interface exceeded the public wall-time limit")
            ready, _, _ = select.select([process.stdout], [], [], remaining)
            if not ready:
                raise TimeoutError("interface exceeded the public wall-time limit")
            chunk = os.read(
                process.stdout.fileno(), min(1_048_576, byte_limit + 1 - total)
            )
            if not chunk:
                break
            pending.extend(chunk)
            total += len(chunk)
            if total > byte_limit:
                raise ValueError("checkpoint stream exceeds byte cap")
            if ready_at is None and len(pending) >= len(CHECKPOINT_PROTOCOL_MAGIC):
                magic = bytes(pending[: len(CHECKPOINT_PROTOCOL_MAGIC)])
                del pending[: len(CHECKPOINT_PROTOCOL_MAGIC)]
                if magic != CHECKPOINT_PROTOCOL_MAGIC:
                    raise ValueError("invalid checkpoint protocol magic")
                ready_at = time.perf_counter()
            while ready_at is not None and len(pending) >= frame_size:
                kind = bytes(pending[:1])
                payload = bytes(pending[1:frame_size])
                del pending[:frame_size]
                point = np.frombuffer(
                    payload, dtype="<f8", count=dimension
                ).astype(np.float64, copy=True)
                if point.shape != (dimension,) or not np.all(np.isfinite(point)):
                    raise ValueError("checkpoint is not one finite vector")
                checkpoints.append(
                    {
                        "kind": "final" if kind == b"F" else "checkpoint",
                        "elapsed_s": min(
                            max(time.perf_counter() - ready_at, 0.0),
                            float(args.time_limit),
                        ),
                        "point": point,
                    }
                )
                if kind == b"F":
                    final_seen = True
                elif kind != b"C":
                    raise ValueError("unknown checkpoint frame type")
        remaining = deadline - time.perf_counter()
        if remaining <= 0 or process.wait(timeout=remaining) != 0:
            raise RuntimeError(
                "interface did not exit successfully within the wall limit"
            )
        if ready_at is None or pending or not final_seen:
            raise ValueError("incomplete checkpoint stream")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()

    final = checkpoints[-1]
    metrics = evaluate_point(case, final["point"])
    metrics["time_limit_sec"] = float(args.time_limit)
    metrics["reported_checkpoints"] = [
        {
            "kind": row["kind"],
            "elapsed_s": row["elapsed_s"],
            **evaluate_point(case, row["point"]),
        }
        for row in checkpoints
    ]
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
