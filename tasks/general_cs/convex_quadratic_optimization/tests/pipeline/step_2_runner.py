#!/usr/bin/env python3
"""Run a QCQP candidate offline and timestamp bounded vector checkpoints."""
from __future__ import annotations

import importlib.util
import os
import select
import shutil
import subprocess
import tempfile
import time

from problem_core import CHECKPOINT_PROTOCOL_MAGIC, MAX_REPORTED_CHECKPOINTS
from numpy_policy import DISABLE_CPU_FEATURES

import numpy as np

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


def _candidate_exec_path() -> str:
    return os.path.join(
        os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"), "candidate_exec.py"
    )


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
            "NPY_DISABLE_CPU_FEATURES": DISABLE_CPU_FEATURES,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    return env


def _case_dimension(instance_path: str) -> int:
    with np.load(instance_path, allow_pickle=False) as raw:
        return int(raw["dimension"])


def _decode_vector(payload: bytes, dimension: int) -> np.ndarray:
    expected = 8 * int(dimension)
    if len(payload) != expected:
        raise ValueError("checkpoint payload has the wrong byte length")
    vector = np.frombuffer(payload, dtype="<f8", count=dimension).astype(
        np.float64, copy=True
    )
    if vector.shape != (dimension,) or not np.all(np.isfinite(vector)):
        raise ValueError("checkpoint is not one finite float64 vector")
    return vector


def run_artifact(
    artifact_dir: str,
    instance_path: str,
    time_limit: float,
    *,
    seed: int = 2026,
    python_executable: str | None = None,
) -> dict:
    interface = os.path.abspath(os.path.join(artifact_dir, "interface.py"))
    result = {
        "status": "error",
        "error": "",
        "elapsed_s": 0.0,
        "ready_elapsed_s": 0.0,
        "cold_elapsed_s": 0.0,
        "checkpoints": [],
    }
    if not os.path.isfile(interface):
        raise RuntimeError("fixed interface.py missing")
    python = python_executable or _venv_python()
    if not (os.path.isfile(python) or os.path.islink(python)):
        raise RuntimeError("candidate venv python missing")

    dimension = _case_dimension(instance_path)
    frame_size = 1 + 8 * dimension
    byte_limit = len(CHECKPOINT_PROTOCOL_MAGIC) + (
        MAX_REPORTED_CHECKPOINTS + 1
    ) * frame_size
    venv_dir = os.path.dirname(os.path.dirname(os.path.abspath(python)))
    proc = None
    ready_at: float | None = None
    started = time.perf_counter()
    deadline = started + float(time_limit)

    with tempfile.TemporaryDirectory(prefix="task_qcqp_exchange_") as exchange:
        os.chmod(exchange, 0o755)
        staged_case = os.path.join(exchange, "instance.npz")
        shutil.copy2(instance_path, staged_case)
        try:
            proc = _load_candidate_exec().popen(
                [
                    python,
                    "-I",
                    interface,
                    "--instance",
                    staged_case,
                    "--time-limit",
                    str(max(0.1, float(time_limit))),
                    "--deadline-monotonic",
                    str(deadline),
                    "--seed",
                    str(int(seed)),
                ],
                artifact_dir=artifact_dir,
                exchange_dir=exchange,
                venv_dir=venv_dir,
                env=_candidate_env(artifact_dir),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=False,
            )
            assert proc.stdout is not None
            pending = bytearray()
            total = 0
            final_seen = False
            protocol_error = ""

            while True:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    result["status"] = "timeout"
                    result["error"] = "worker exceeded wall-time limit"
                    return result
                ready, _, _ = select.select([proc.stdout], [], [], remaining)
                if not ready:
                    result["status"] = "timeout"
                    result["error"] = "worker exceeded wall-time limit"
                    return result
                capacity = byte_limit + 1 - total
                if capacity <= 0:
                    protocol_error = "checkpoint stream exceeds byte cap"
                    break
                chunk = os.read(proc.stdout.fileno(), min(1_048_576, capacity))
                if not chunk:
                    break
                pending.extend(chunk)
                total += len(chunk)
                if total > byte_limit:
                    protocol_error = "checkpoint stream exceeds byte cap"
                    break

                if ready_at is None and len(pending) >= len(CHECKPOINT_PROTOCOL_MAGIC):
                    magic = bytes(pending[: len(CHECKPOINT_PROTOCOL_MAGIC)])
                    del pending[: len(CHECKPOINT_PROTOCOL_MAGIC)]
                    if magic != CHECKPOINT_PROTOCOL_MAGIC:
                        protocol_error = "invalid checkpoint protocol magic"
                        break
                    ready_at = time.perf_counter()
                    result["ready_elapsed_s"] = max(0.0, ready_at - started)

                while ready_at is not None and len(pending) >= frame_size:
                    if final_seen:
                        protocol_error = "checkpoint frame follows final result"
                        break
                    kind = bytes(pending[:1])
                    payload = bytes(pending[1:frame_size])
                    del pending[:frame_size]
                    try:
                        vector = _decode_vector(payload, dimension)
                    except ValueError as exc:
                        protocol_error = str(exc)
                        break
                    elapsed = min(
                        max(time.perf_counter() - ready_at, 0.0), float(time_limit)
                    )
                    if kind == b"C":
                        if len(result["checkpoints"]) >= MAX_REPORTED_CHECKPOINTS:
                            protocol_error = "checkpoint count exceeds public cap"
                            break
                        result["checkpoints"].append(
                            {
                                "kind": "checkpoint",
                                "elapsed_s": elapsed,
                                "solution": vector,
                            }
                        )
                    elif kind == b"F":
                        final_seen = True
                        result["checkpoints"].append(
                            {
                                "kind": "final",
                                "elapsed_s": elapsed,
                                "solution": vector,
                            }
                        )
                    else:
                        protocol_error = "unknown checkpoint frame type"
                        break
                if protocol_error:
                    break

            if protocol_error:
                result["error"] = protocol_error
                return result
            if ready_at is None or pending or not final_seen:
                result["error"] = "incomplete checkpoint stream"
                return result
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                result["status"] = "timeout"
                result["error"] = "worker exceeded wall-time limit"
                return result
            try:
                returncode = proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                result["status"] = "timeout"
                result["error"] = "worker exceeded wall-time limit"
                return result
            if returncode != 0:
                result["error"] = f"worker exited with code {returncode}"
                return result
            result["status"] = "ok"
            return result
        except Exception as exc:
            # Candidate exceptions and malformed output are handled above as
            # ordinary case failures. Errors in the trusted launch/read path
            # invalidate the evaluation instead of looking like solver losses.
            raise RuntimeError(
                f"candidate harness failure: {type(exc).__name__}: {exc}"
            ) from exc
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
            if proc is not None:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            finished = time.perf_counter()
            cold_elapsed = max(0.0, finished - started)
            result["cold_elapsed_s"] = cold_elapsed
            result["elapsed_s"] = (
                max(0.0, finished - ready_at) if ready_at is not None else cold_elapsed
            )
            if (
                result["status"] == "ok"
                and cold_elapsed > float(time_limit) + 0.05
            ):
                result["status"] = "timeout"
                result["error"] = "worker returned over wall-time limit"
