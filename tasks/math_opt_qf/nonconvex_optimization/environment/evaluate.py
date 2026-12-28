#!/usr/bin/env python3
"""Run the fixed interface on one public transformed-Rosenbrock instance."""
from __future__ import annotations

import argparse
import json
import math
import os
import select
import subprocess
import sys
import time
from pathlib import Path

from numpy_policy import enforce_numpy_policy

enforce_numpy_policy()

import numpy as np  # noqa: E402

from landscapes import (
    REGRET_TARGET_EXPONENTS,
    REGRET_TARGETS,
    evaluate,
    instance_wall_sec,
    load_instance,
    prepare_instance,
    query_budget,
    record_target_hits,
    target_hitting_auc,
)

MAX_PROTOCOL_LINE = 2_000_000


def _readline(stream, pending: bytearray, deadline: float) -> bytes:
    while True:
        newline = pending.find(b"\n")
        if newline >= 0:
            if newline > MAX_PROTOCOL_LINE:
                raise ValueError("protocol message too large")
            raw = bytes(pending[:newline])
            del pending[: newline + 1]
            return raw
        if len(pending) > MAX_PROTOCOL_LINE:
            raise ValueError("protocol message too large")
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            raise TimeoutError("interface exceeded the public wall-time limit")
        ready, _, _ = select.select([stream], [], [], remaining)
        if not ready:
            raise TimeoutError("interface exceeded the public wall-time limit")
        chunk = os.read(
            stream.fileno(), min(65_536, MAX_PROTOCOL_LINE + 1 - len(pending))
        )
        if not chunk:
            raise EOFError("interface exited before returning a result")
        pending.extend(chunk)


def _send(stream, message: dict, deadline: float) -> None:
    payload = json.dumps(message, separators=(",", ":")).encode() + b"\n"
    offset = 0
    while offset < len(payload):
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            raise TimeoutError("interface exceeded the public wall-time limit")
        _, ready, _ = select.select([], [stream], [], remaining)
        if not ready:
            raise TimeoutError("interface exceeded the public wall-time limit")
        try:
            count = os.write(stream.fileno(), payload[offset:])
        except BlockingIOError:
            continue
        if count <= 0:
            raise BrokenPipeError("interface protocol pipe closed")
        offset += count


def _oracle_value_gradient(instance: dict, point: np.ndarray):
    try:
        return evaluate(instance, point)
    except Exception as exc:
        raise RuntimeError("public landscape evaluation failed") from exc


def run_instance(
    instance: dict,
    *,
    budget: int | None = None,
    seed: int = 1729,
    time_limit: float | None = None,
) -> dict:
    """Report a case zero for candidate failure; propagate harness errors."""
    instance = prepare_instance(instance)
    budget = query_budget(instance) if budget is None else budget
    if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
        raise ValueError("query budget must be a positive integer")
    time_limit = instance_wall_sec(instance) if time_limit is None else time_limit
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("time limit must be finite and positive")
    dimension = int(instance["dimension"])
    lower, upper = map(float, instance["bounds"])
    f_star = float(instance.get("f_star", 0.0))
    target_hits: list[int | None] = [None] * len(REGRET_TARGETS)
    queried: set[bytes] = set()
    calls = 0
    best = float("inf")
    started = time.perf_counter()
    deadline = started + time_limit
    status, error = "error", ""
    interface = Path(__file__).resolve().parent / "interface.py"
    process = subprocess.Popen(
        [sys.executable, str(interface)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,
    )
    try:
        assert process.stdin is not None and process.stdout is not None
        os.set_blocking(process.stdin.fileno(), False)
        init = {
            "dimension": dimension,
            "bounds": [[lower, upper]] * dimension,
            "budget": budget,
            "optimizer_seed": int(seed),
        }
        _send(process.stdin, init, deadline)
        pending = bytearray()
        while True:
            message = json.loads(_readline(process.stdout, pending, deadline))
            if not isinstance(message, dict):
                raise ValueError("protocol message must be a JSON object")
            if message.get("type") == "query":
                if calls >= budget:
                    reply = {"type": "error", "error": "budget exhausted"}
                else:
                    calls += 1
                    try:
                        point = np.asarray(message.get("x"), dtype=np.float64)
                        valid = (
                            point.shape == (dimension,)
                            and bool(np.all(np.isfinite(point)))
                            and bool(np.all(point >= lower))
                            and bool(np.all(point <= upper))
                        )
                    except Exception:
                        point = np.empty(0, dtype=np.float64)
                        valid = False
                    if valid:
                        value, gradient = _oracle_value_gradient(instance, point)
                        queried.add(point.tobytes())
                        if math.isfinite(value):
                            best = min(best, float(value))
                            record_target_hits(
                                target_hits,
                                best,
                                float(instance["normalizer"]),
                                calls,
                                f_star=f_star,
                            )
                    else:
                        value, gradient = 1e300, np.zeros(dimension, dtype=np.float64)
                    reply = {
                        "type": "observation",
                        "value": float(value),
                        "gradient": np.asarray(gradient, dtype=np.float64).tolist(),
                    }
                _send(process.stdin, reply, deadline)
                continue
            if message.get("type") != "result":
                raise ValueError("unknown interface protocol message")
            returned = np.asarray(message.get("x"), dtype=np.float64)
            if (
                returned.shape != (dimension,)
                or not np.all(np.isfinite(returned))
                or not np.all(returned >= lower)
                or not np.all(returned <= upper)
            ):
                raise ValueError("interface returned an invalid point")
            if returned.tobytes() not in queried and calls < budget:
                calls += 1
                value, _ = _oracle_value_gradient(instance, returned)
                queried.add(returned.tobytes())
                best = min(best, float(value))
                record_target_hits(
                    target_hits,
                    best,
                    float(instance["normalizer"]),
                    calls,
                    f_star=f_star,
                )
            break
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            raise TimeoutError("interface exceeded the public wall-time limit")
        returncode = process.wait(timeout=remaining)
        if returncode:
            error = f"interface exited with code {returncode}"
        elif not queried:
            error = "interface made no valid query"
        else:
            status = "ok"
    except (TimeoutError, subprocess.TimeoutExpired):
        status, error = "timeout", "interface exceeded the public wall-time limit"
    except (EOFError, ValueError, TypeError, BrokenPipeError) as exc:
        error = f"interface failure: {type(exc).__name__}: {exc}"
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()

    return {
        "score": target_hitting_auc(target_hits, budget) if status == "ok" else 0.0,
        "status": status,
        "error": error,
        "queries": calls,
        "best_value": best if math.isfinite(best) else None,
        "elapsed_s": time.perf_counter() - started,
        "targets_hit": sum(hit is not None for hit in target_hits),
        "target_hit_queries": {
            f"1e-{exponent}": hit
            for exponent, hit in zip(REGRET_TARGET_EXPONENTS, target_hits, strict=True)
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("instance")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--time-limit", type=float)
    args = parser.parse_args()
    result = run_instance(
        load_instance(args.instance), budget=args.budget,
        seed=args.seed, time_limit=args.time_limit,
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
