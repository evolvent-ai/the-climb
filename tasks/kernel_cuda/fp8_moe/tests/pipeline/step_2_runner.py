"""Measure solutions with the flashinfer-bench benchmark, run inside the candidate jail.

Each leg stages a trace-set directory (definition, the 45 replays in this
run's order, their safetensors, the leg's solutions) and runs
``bench_driver.py`` over it through candidate_exec, one stock benchmark run
per leg. The candidate leg holds the FlashInfer denominator and the
candidate; the reference leg holds the denominator and the four ladder rungs,
so every speedup divides by a denominator timed in the same run. The stress
leg replays the no-local-expert edge with the candidate alone, correctness
only. The memo gate is one more jailed run over the candidate.
"""
from __future__ import annotations

import importlib.util
import json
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
BASELINE = "flashinfer_wrapper_9sdjf3"
TIERS = ("L0", "L1", "L2", "L3")

VENV_DIR = "/opt/fib-venv"
VENV_PY = f"{VENV_DIR}/bin/python"
CANDIDATE_EXEC = Path(os.environ.get("TASK_INFRA_DIR", "/opt/task_infra")) / "candidate_exec.py"

# The task's protocol; scripts/run_dev.py measures at the same numbers and
# step_3_scorer applies its matched ratio.
PROTOCOL = {
    "timeout_seconds": 1800,
    "profile_baseline": False,
    "warmup_runs": 10,
    "iterations": 50,
    "num_trials": 3,
    "atol": 1.0,
    "rtol": 0.3,
    "required_matched_ratio": 0.9,
}
# What the benchmark runs at: every row is timed, and the task applies
# PROTOCOL's ratio in step_3, so the denominator is timed unconditionally, as
# in the contest. 1e-9 is the smallest ratio BenchmarkConfig accepts.
BENCH_CONFIG = {**PROTOCOL, "required_matched_ratio": 1e-9}
# The no-local-expert edge is correctness only; its timing is never read.
STRESS_CONFIG = {**BENCH_CONFIG, "warmup_runs": 0, "iterations": 1, "num_trials": 1}
# Leg walls, each above the 1800 s per-call timeout; they sum to
# [budgets].infer_wall_sec = 7000, 200 s under the 7200 s verifier kill.
WALL_SEC = {"candidate": 2200.0, "stress": 1900.0, "reference": 2900.0}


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


def _jailed(script: Path, protocol: dict, definition, workloads, solutions, *, seed: int, timeout: float, out_name: str, log_path: Path) -> str:
    """Stage a trace set next to ``script`` and run it in the jail; returns the output file's text."""
    stage = Path(tempfile.mkdtemp(prefix="task_stage_", dir="/tmp"))
    out_dir = Path(tempfile.mkdtemp(prefix="task_out_", dir="/tmp"))
    os.chmod(stage, 0o755)
    try:
        _stage_trace_set(stage, definition, workloads, solutions)
        (stage / "protocol.json").write_text(json.dumps(protocol))
        shutil.copyfile(script, stage / script.name)
        argv = [VENV_PY, "-I", str(stage / script.name), str(stage), str(seed), str(out_dir / out_name)]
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


def _bench(name: str, config: dict, solutions: list[Solution], definition, workloads, *, seed: int, deadline: float, traces_dir: Path) -> list[Trace]:
    started = time.monotonic()
    out = _jailed(
        PIPELINE_DIR / "bench_driver.py", config, definition, workloads, solutions,
        seed=seed, timeout=max(1.0, deadline - started), out_name="traces.jsonl",
        log_path=traces_dir / f"{name}_bench.log",
    )
    names = ", ".join(solution.name for solution in solutions)
    print(f"[step_2] {name} leg: {names}: {time.monotonic() - started:.1f}s", file=sys.stderr)
    traces = _read_traces(out)
    save_jsonl_file(traces, traces_dir / f"{name}_traces.jsonl")
    return traces


def run_leg(name: str, solutions: list[Solution], definition, workloads, *, seed: int, traces_dir: Path) -> tuple[list[Trace], float]:
    """Benchmark the leg's solutions, denominator included, in one seed-shuffled run; returns the traces and the leg's deadline."""
    order = list(solutions)
    random.Random(f"{name}:{seed}").shuffle(order)
    deadline = time.monotonic() + WALL_SEC[name]
    return _bench(name, BENCH_CONFIG, order, definition, workloads, seed=seed, deadline=deadline, traces_dir=traces_dir), deadline


def run_stress(candidate: Solution, definition, workloads, *, seed: int, traces_dir: Path) -> list[Trace]:
    deadline = time.monotonic() + WALL_SEC["stress"]
    return _bench("stress", STRESS_CONFIG, [candidate], definition, workloads, seed=seed, deadline=deadline, traces_dir=traces_dir)


def run_memo_gate(candidate: Solution, definition, workloads, *, seed: int, timeout: float, traces_dir: Path) -> dict:
    out = _jailed(
        PIPELINE_DIR / "memo_gate.py", PROTOCOL, definition, workloads, [candidate],
        seed=seed, timeout=timeout, out_name="memo.json",
        log_path=traces_dir / "memo_gate.log",
    )
    (traces_dir / "memo_gate.json").write_text(out, encoding="utf-8")
    return json.loads(out)


def _ran(traces: list[Trace], name: str) -> bool:
    """Every replay of the solution built and ran; the matched-ratio bar is step_3's."""
    rows = [trace for trace in traces if trace.solution == name]
    return bool(rows) and all(trace.evaluation.status == EvaluationStatus.PASSED for trace in rows)


def run(candidate: Solution, *, seed: int, include_references: bool, traces_dir: Path) -> dict:
    """Measure the candidate leg, the stress leg, the memo gate (and the reference leg for final scoring)."""
    dataset = TraceSet.from_path(str(TESTS_DIR / "dataset"))
    definition = dataset.definitions[DEFINITION]
    baseline = next(solution for solution in dataset.solutions[DEFINITION] if solution.name == BASELINE)
    workloads = fixed_set.make_workloads(dataset, seed)
    result = {"candidate_name": candidate.name, "workloads": workloads, "memo": {}}
    result["candidate_traces"], deadline = run_leg("candidate", [baseline, candidate], definition, workloads, seed=seed, traces_dir=traces_dir)
    if _ran(result["candidate_traces"], candidate.name):
        result["memo"] = run_memo_gate(
            candidate, definition, workloads,
            seed=seed, timeout=max(1.0, deadline - time.monotonic()), traces_dir=traces_dir,
        )
    result["stress_traces"] = run_stress(candidate, definition, fixed_set.stress_workloads(dataset), seed=seed, traces_dir=traces_dir)
    if include_references:
        references = [
            Solution.model_validate_json((TESTS_DIR / "_solution" / tier / "solution.json").read_text(encoding="utf-8"))
            for tier in TIERS
        ]
        result["reference_names"] = [solution.name for solution in references]
        result["reference_traces"], _ = run_leg("reference", [baseline, *references], definition, workloads, seed=seed, traces_dir=traces_dir)
    return result
