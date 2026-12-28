#!/usr/bin/env python3
"""Serve a counted oracle to candidate code inside the candidate-exec jail."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import select
import subprocess
import tempfile
import time

from numpy_policy import DISABLE_CPU_FEATURES, enforce_numpy_policy

enforce_numpy_policy()

import numpy as np  # noqa: E402

from landscape_core import REGRET_TARGETS, evaluate, prepare_instance, query_budget, record_target_hits

_MAX_PROTOCOL_LINE = 2_000_000

_GRADER_ENV_KEYS = {
    "APP_DIR",
    "FIXED_FILES_JSON",
    "HANDOUT_DIR",
    "TASK_APP_DIR",
    "TASK_INFRA_DIR",
    "TASK_ORACLE_CMD",
    "TASK_SERVER",
    "TASK_SOCK",
    "TASK_TESTS_DIR",
    "LOG_DIR",
    "TESTS_DIR",
}


def _oracle_value_gradient(instance: dict, point: np.ndarray):
    try:
        return evaluate(instance, point)
    except Exception as exc:
        raise RuntimeError("trusted landscape evaluation failed") from exc


def _candidate_exec_path() -> str:
    return os.path.join(os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"), "candidate_exec.py")


def _load_candidate_exec():
    path = _candidate_exec_path()
    spec = importlib.util.spec_from_file_location("task_candidate_exec", path)
    if spec is None or spec.loader is None:
        raise OSError(f"candidate executor unavailable at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _venv_python() -> str:
    venv = os.environ.get("TASK_PREBUILT_VENV", "/app/.venv")
    for name in ("python", "python3"):
        path = os.path.join(venv, "bin", name)
        if os.path.isfile(path) or os.path.islink(path):
            return path
    return os.path.join(venv, "bin", "python")


def _candidate_env(artifact_dir: str) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in _GRADER_ENV_KEYS and not key.startswith("TASK_")
    }
    env.update(
        {
            "PYTHONPATH": artifact_dir,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_CORETYPE": "Haswell",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "NPY_DISABLE_CPU_FEATURES": DISABLE_CPU_FEATURES,
        }
    )
    return env


def _send_message(stream, message: dict, deadline: float) -> None:
    """Write one protocol message without allowing pipe backpressure to evade time."""
    payload = json.dumps(message, separators=(",", ":")).encode("utf-8") + b"\n"
    offset = 0
    while offset < len(payload):
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            raise TimeoutError("worker exceeded wall-time limit")
        _, ready, _ = select.select([], [stream], [], remaining)
        if not ready:
            raise TimeoutError("worker exceeded wall-time limit")
        try:
            written = os.write(stream.fileno(), payload[offset:])
        except BlockingIOError:
            continue
        if written <= 0:
            raise BrokenPipeError("oracle protocol pipe closed")
        offset += written


def _read_message(stream, pending: bytearray, deadline: float) -> dict:
    """Read one bounded JSON line without letting readline allocate unbounded memory."""
    while True:
        newline = pending.find(b"\n")
        if newline >= 0:
            if newline > _MAX_PROTOCOL_LINE:
                raise ValueError("protocol message too large")
            raw = bytes(pending[:newline])
            del pending[: newline + 1]
            try:
                message = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("invalid JSON protocol message") from exc
            if not isinstance(message, dict):
                raise ValueError("protocol message must be a JSON object")
            return message
        if len(pending) > _MAX_PROTOCOL_LINE:
            raise ValueError("protocol message too large")
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            raise TimeoutError("worker exceeded wall-time limit")
        ready, _, _ = select.select([stream], [], [], remaining)
        if not ready:
            raise TimeoutError("worker exceeded wall-time limit")
        chunk = os.read(
            stream.fileno(),
            min(65_536, _MAX_PROTOCOL_LINE + 1 - len(pending)),
        )
        if not chunk:
            raise EOFError("worker exited before result")
        pending.extend(chunk)


def run_artifact(
    artifact_dir: str,
    instance: dict,
    time_limit: float,
    *,
    optimizer_seed: int = 1729,
    python_executable: str | None = None,
) -> dict:
    instance = prepare_instance(instance)
    interface = os.path.abspath(os.path.join(artifact_dir, "interface.py"))
    budget = query_budget(instance)
    target_hits: list[int | None] = [None] * len(REGRET_TARGETS)
    normalizer = max(float(instance["normalizer"]), 1e-12)
    f_star = float(instance.get("f_star", 0.0))
    out = {
        "status": "error",
        "error": "",
        "elapsed_s": 0.0,
        "calls": 0,
        "best_value": float("inf"),
        "target_hits": target_hits,
        "query_budget": budget,
    }
    if not os.path.isfile(interface):
        raise RuntimeError("fixed interface.py missing")

    python = python_executable or _venv_python()
    if not (os.path.isfile(python) or os.path.islink(python)):
        raise RuntimeError("candidate venv python missing")
    venv_dir = os.path.dirname(os.path.dirname(os.path.abspath(python)))
    dimension = int(instance["dimension"])
    lower, upper = map(float, instance["bounds"])
    init = {
        "dimension": dimension,
        "bounds": [[lower, upper]] * dimension,
        "budget": budget,
        "optimizer_seed": int(optimizer_seed),
    }

    queried: set[bytes] = set()
    best = float("inf")
    calls = 0
    proc = None
    start = time.perf_counter()
    deadline = start + float(time_limit)
    with tempfile.TemporaryDirectory(prefix="task_rosenbrock_exchange_") as exchange:
        os.chmod(exchange, 0o755)
        # Executor setup is part of the trusted harness. A broken jail must
        # fail the complete evaluation instead of becoming a scored case loss.
        proc = _load_candidate_exec().popen(
            [python, interface],
            artifact_dir=artifact_dir,
            exchange_dir=exchange,
            venv_dir=venv_dir,
            env=_candidate_env(artifact_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=False,
        )
        try:
            assert proc.stdin is not None and proc.stdout is not None
            os.set_blocking(proc.stdin.fileno(), False)
            _send_message(proc.stdin, init, deadline)
            pending = bytearray()
            got_result = False
            while True:
                try:
                    message = _read_message(proc.stdout, pending, deadline)
                except TimeoutError:
                    out["status"] = "timeout"
                    out["error"] = "worker exceeded wall-time limit"
                    break
                except (EOFError, ValueError) as exc:
                    out["error"] = str(exc)
                    break

                if message.get("type") == "query":
                    if calls >= budget:
                        _send_message(
                            proc.stdin,
                            {"type": "error", "error": "budget exhausted"},
                            deadline,
                        )
                        continue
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
                                target_hits, best, normalizer, calls, f_star=f_star
                            )
                    else:
                        value = 1e300
                        gradient = np.zeros(dimension, dtype=np.float64)
                    _send_message(
                        proc.stdin,
                        {
                            "type": "observation",
                            "value": float(value),
                            "gradient": np.asarray(gradient, dtype=np.float64).tolist(),
                        },
                        deadline,
                    )
                    continue

                if message.get("type") == "result":
                    got_result = True
                    try:
                        returned = np.asarray(message.get("x"), dtype=np.float64)
                        valid_return = (
                            returned.shape == (dimension,)
                            and bool(np.all(np.isfinite(returned)))
                            and bool(np.all(returned >= lower))
                            and bool(np.all(returned <= upper))
                        )
                    except Exception:
                        valid_return = False
                    if not valid_return:
                        out["error"] = "worker returned an invalid result point"
                        break
                    if valid_return and returned.tobytes() not in queried and calls < budget:
                        calls += 1
                        value, _ = _oracle_value_gradient(instance, returned)
                        queried.add(returned.tobytes())
                        best = min(best, float(value))
                        record_target_hits(
                            target_hits, best, normalizer, calls, f_star=f_star
                        )
                    break

                out["error"] = "unknown protocol message type"
                break

            if got_result and not out["error"] and not queried:
                out["error"] = "worker made no valid query"
            if got_result and not out["error"]:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise TimeoutError("worker exceeded wall-time limit")
                try:
                    returncode = proc.wait(timeout=remaining)
                except subprocess.TimeoutExpired as exc:
                    raise TimeoutError("worker exceeded wall-time limit") from exc
                if returncode != 0:
                    out["error"] = f"worker exited with code {returncode}"
                else:
                    out["status"] = "ok"
        except TimeoutError:
            out["status"] = "timeout"
            out["error"] = "worker exceeded wall-time limit"
        except (EOFError, ValueError, TypeError, BrokenPipeError) as exc:
            out["error"] = f"worker failure: {type(exc).__name__}: {exc}"
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
            if proc is not None:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            out["elapsed_s"] = time.perf_counter() - start
            if out["status"] == "ok" and out["elapsed_s"] > float(time_limit) + 0.05:
                out["status"] = "timeout"
                out["error"] = "worker returned over wall-time limit"
            out["calls"] = calls
            out["best_value"] = best
            out["target_hits"] = target_hits
    return out
