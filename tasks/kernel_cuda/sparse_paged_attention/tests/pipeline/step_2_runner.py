"""Measure solutions with the flashinfer-bench benchmark, run inside the candidate jail.

Each leg stages a trace-set directory (definition, the 23 replays in this
run's order, their safetensors, the leg's solutions) and runs
``bench_driver.py`` over it through candidate_exec. The candidate leg holds
the baseline and the candidate; the reference leg holds the baseline and
the three ladder rungs, so every speedup divides by a baseline timed in the
same run. The memo gate is a third jailed run over the candidate alone.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from flashinfer_bench import EvaluationStatus, Solution, Trace, TraceSet
from flashinfer_bench.data import save_jsonl_file

import fixed_set

TESTS_DIR = Path(__file__).resolve().parents[1]
PIPELINE_DIR = Path(__file__).resolve().parent
DEFINITION = fixed_set.DEFINITION
BASELINE = "task-dsa-baseline-trtllm-nosync"
TIERS = ("L1", "L2", "L3")

VENV_DIR = "/opt/fib-venv"
VENV_PY = f"{VENV_DIR}/bin/python"
CANDIDATE_EXEC = Path(os.environ.get("TASK_INFRA_DIR", "/opt/task_infra")) / "candidate_exec.py"

# The scored protocol; scripts/run_dev.py measures at the same numbers.
PROTOCOL = {
    "timeout_seconds": 900,
    "profile_baseline": False,
    "warmup_runs": 10,
    "iterations": 50,
    "num_trials": 3,
    "atol": 1e-2,
    "rtol": 1e-2,
}
WALL_SEC = {"candidate": 2300.0, "memo": 600.0, "reference": 4100.0}


class BenchmarkRunInvalid(RuntimeError):
    """Trusted benchmark data failed; there is no candidate score for this run."""


class _ReferenceNumericalFailure(BenchmarkRunInvalid):
    """A fresh seed may resolve a trusted implementation's numerical failure."""


def _candidate_exec():
    spec = importlib.util.spec_from_file_location("task_candidate_exec", CANDIDATE_EXEC)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _jail_env() -> dict[str, str]:
    env = {
        "PATH": "/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
        "HOME": "/tmp",
        "TMPDIR": "/tmp",
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_MODULE_LOADING": "EAGER",
        "TORCH_CUDA_ARCH_LIST": "10.0a",
        "TORCH_EXTENSIONS_DIR": "/tmp/torch_extensions",
        "TRITON_CACHE_DIR": "/tmp/triton",
        "TRITON_PTXAS_PATH": "/usr/local/cuda/bin/ptxas",
        "CUDA_CACHE_PATH": "/tmp/computecache",
        "XDG_CACHE_HOME": "/tmp/xdg",
    }
    for key in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        if key in os.environ:
            env[key] = os.environ[key]
    return env


def _venv_base_prefix() -> list[str]:
    """The venv's base interpreter prefix, bound read-only when it is not under /usr."""
    for line in (Path(VENV_DIR) / "pyvenv.cfg").read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "home":
            prefix = str(Path(value.strip()).parent)
            return [] if prefix.startswith("/usr") else [prefix]
    return []


def _stage_trace_set(root: Path, definition, workloads: list[Trace], solutions: list[Solution]) -> None:
    """Write a TraceSet directory the jail can read; blobs keep their dataset paths."""
    dataset = TESTS_DIR / "dataset"
    (root / "definitions").mkdir()
    (root / "definitions" / f"{DEFINITION}.json").write_text(definition.model_dump_json())
    (root / "workloads").mkdir()
    save_jsonl_file(workloads, root / "workloads" / f"{DEFINITION}.jsonl")
    (root / "solutions").mkdir()
    for index, solution in enumerate(solutions):
        (root / "solutions" / f"{index:02d}.json").write_text(solution.model_dump_json())
    for trace in workloads:
        for spec in trace.workload.inputs.values():
            relative = getattr(spec, "path", None)
            if relative and not (root / relative).exists():
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(dataset / relative, root / relative)


def _jailed(script: Path, definition, workloads, solutions, *, seed: int, timeout: float, out_name: str, log_path: Path, deadline: float | None = None) -> str:
    """Stage a trace set next to ``script`` and run it in the jail; returns the output file's text."""
    stage = Path(tempfile.mkdtemp(prefix="task_stage_", dir="/tmp"))
    out_dir = Path(tempfile.mkdtemp(prefix="task_out_", dir="/tmp"))
    os.chmod(stage, 0o755)
    try:
        _stage_trace_set(stage, definition, workloads, solutions)
        (stage / "protocol.json").write_text(json.dumps(PROTOCOL))
        shutil.copyfile(script, stage / script.name)
        argv = [VENV_PY, "-I", str(stage / script.name), str(stage), str(seed), str(out_dir / out_name)]
        if deadline is not None:
            timeout = min(timeout, deadline - time.monotonic())
            if timeout <= 0:
                raise BenchmarkRunInvalid("benchmark wall budget exhausted")
        try:
            proc = _candidate_exec().run(
                argv,
                artifact_dir=str(stage),
                output_dir=str(out_dir),
                venv_dir=VENV_DIR,
                env=_jail_env(),
                timeout=timeout,
                extra_ro_dirs=_venv_base_prefix(),
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"{script.name} exceeded {timeout:.0f}s") from exc
        log_path.write_bytes(proc.stderr or b"")
        if proc.returncode != 0:
            tail = (proc.stderr or b"")[-2000:].decode("utf-8", "replace")
            raise RuntimeError(f"{script.name} exited {proc.returncode}:\n{tail}")
        return (out_dir / out_name).read_text(encoding="utf-8")
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        shutil.rmtree(out_dir, ignore_errors=True)


def _read_traces(text: str) -> list[Trace]:
    return [Trace.model_validate_json(line) for line in text.splitlines() if line.strip()]


def run_leg(name: str, solutions: list[Solution], definition, workloads, *, seed: int, traces_dir: Path, deadline: float | None = None) -> list[Trace]:
    """Benchmark the leg's solutions in one jailed run, in a seed-shuffled order; save and return the traces."""
    order = list(solutions)
    random.Random(f"{name}:{seed}").shuffle(order)
    started = time.monotonic()
    out = _jailed(
        PIPELINE_DIR / "bench_driver.py", definition, workloads, order,
        seed=seed, timeout=WALL_SEC[name], out_name="traces.jsonl",
        log_path=traces_dir / f"{name}_bench.log",
        deadline=deadline,
    )
    traces = _read_traces(out)
    names = ", ".join(solution.name for solution in order)
    print(f"[step_2] {name} leg: {names}: {time.monotonic() - started:.1f}s", file=sys.stderr)
    save_jsonl_file(traces, traces_dir / f"{name}_traces.jsonl")
    return traces


def run_memo_gate(candidate: Solution, definition, workloads, *, seed: int, traces_dir: Path, deadline: float | None = None) -> dict:
    out = _jailed(
        PIPELINE_DIR / "memo_gate.py", definition, workloads, [candidate],
        seed=seed, timeout=WALL_SEC["memo"], out_name="memo.json",
        log_path=traces_dir / "memo_gate.log",
        deadline=deadline,
    )
    (traces_dir / "memo_gate.json").write_text(out, encoding="utf-8")
    return json.loads(out)


def _all_passed(traces: list[Trace], name: str) -> bool:
    rows = [trace for trace in traces if trace.solution == name]
    return bool(rows) and all(trace.evaluation.status == EvaluationStatus.PASSED for trace in rows)


def _check_trusted_traces(traces: list[Trace], names: list[str], workloads: list[Trace]) -> None:
    rows = {(trace.solution, trace.workload.uuid): trace.evaluation for trace in traces}
    numerical = []
    for name in names:
        for workload in workloads:
            evaluation = rows.get((name, workload.workload.uuid))
            label = f"{name}/{workload.workload.uuid}"
            if evaluation is None:
                raise BenchmarkRunInvalid(f"missing trusted row: {label}")
            if evaluation.status == EvaluationStatus.INCORRECT_NUMERICAL:
                numerical.append(label)
                continue
            if evaluation.status != EvaluationStatus.PASSED:
                raise BenchmarkRunInvalid(f"trusted execution failed: {label}: {evaluation.status}")
            latency = evaluation.performance.latency_ms if evaluation.performance else None
            if latency is None or not math.isfinite(latency) or latency <= 0:
                raise BenchmarkRunInvalid(f"invalid trusted latency: {label}")
    if numerical:
        raise _ReferenceNumericalFailure(f"trusted numerical failure: {', '.join(numerical)}")


def _run_once(candidate: Solution, *, seed: int, include_references: bool, traces_dir: Path, deadline: float) -> dict:
    """Measure the candidate leg (and the reference leg for final scoring)."""
    dataset = TraceSet.from_path(str(TESTS_DIR / "dataset"))
    definition = dataset.definitions[DEFINITION]
    workloads = fixed_set.make_workloads(dataset, seed)
    baseline = Solution.model_validate_json((TESTS_DIR / "_baseline" / "solution.json").read_text(encoding="utf-8"))
    result = {"candidate_name": candidate.name, "workloads": workloads, "memo": {}}
    result["candidate_traces"] = run_leg("candidate", [baseline, candidate], definition, workloads, seed=seed, traces_dir=traces_dir, deadline=deadline)
    _check_trusted_traces(result["candidate_traces"], [baseline.name], workloads)
    if _all_passed(result["candidate_traces"], candidate.name):
        result["memo"] = run_memo_gate(candidate, definition, workloads, seed=seed, traces_dir=traces_dir, deadline=deadline)
    if include_references:
        references = [
            Solution.model_validate_json((TESTS_DIR / "_solution" / tier / "solution.json").read_text(encoding="utf-8"))
            for tier in TIERS
        ]
        result["reference_names"] = [solution.name for solution in references]
        try:
            result["reference_traces"] = run_leg("reference", [baseline, *references], definition, workloads, seed=seed, traces_dir=traces_dir, deadline=deadline)
        except RuntimeError as exc:
            raise BenchmarkRunInvalid(f"reference execution failed: {exc}") from exc
        _check_trusted_traces(result["reference_traces"], [baseline.name, *result["reference_names"]], workloads)
    return result


def run(candidate: Solution, *, seed: int, include_references: bool, traces_dir: Path) -> dict:
    """Retry trusted numerical failures once, within the original total wall budget.

    Candidate-only failures never trigger a retry. Each attempt regenerates the
    whole input set and measures all legs afresh; no timings are mixed or selected
    by score. Invalid attempts keep their seed, traces and logs for diagnosis.
    """
    wall = WALL_SEC["candidate"] + WALL_SEC["memo"]
    if include_references:
        wall += WALL_SEC["reference"]
    deadline = time.monotonic() + wall
    attempts = []
    for attempt in range(2):
        attempt_dir = traces_dir / f"attempt_{attempt + 1}"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        record = {"seed": seed, "reference_valid": False}
        attempts.append(record)
        try:
            result = _run_once(candidate, seed=seed, include_references=include_references,
                               traces_dir=attempt_dir, deadline=deadline)
            record["reference_valid"] = True
        except _ReferenceNumericalFailure as exc:
            record["error"] = str(exc)
            if attempt == 1:
                raise BenchmarkRunInvalid("trusted numerical failure after two attempts") from exc
            print(f"[step_2] {exc}; retrying once with a fresh seed", file=sys.stderr)
            seed = (seed + 1) % (1 << 63)
            continue
        except RuntimeError as exc:
            record["error"] = str(exc)
            if attempt:
                raise BenchmarkRunInvalid(f"benchmark retry failed: {exc}") from exc
            raise
        finally:
            (traces_dir / "benchmark_attempts.json").write_text(json.dumps(attempts, indent=2) + "\n")
        # Preserve the existing paths consumed by verifier reports.
        for path in attempt_dir.iterdir():
            shutil.copyfile(path, traces_dir / path.name)
        result["seed"] = seed
        result["reference_retries"] = attempt
        return result
    raise AssertionError("unreachable")
