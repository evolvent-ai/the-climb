"""Judge and time solutions inside the candidate jail: the Muon quality gates, then the flashinfer-bench benchmark.

A run first synthesizes every case's momentum matrix once, with the same
scripts/muon_quality.py the quality check runs, into a run-scoped operand
directory, and names each file as its workload's ``M`` input: the benchmark
times the matrix the quality check judged. Each jailed run then stages a
trace-set directory (definition, the 189 cases in this run's order, the
run's solutions) and runs one grader script over it through candidate_exec,
with the operand directory bound read-only. ``quality_check.py`` judges every
case of every staged solution with scripts/muon_quality.py, taken from the
grader's handout copy; ``bench_driver.py`` times the staged solutions with
the stock benchmark. The candidate leg holds the baseline and the candidate;
the reference leg holds the baseline and the three ladder rungs, so every
speedup divides by a baseline timed in the same run. A benchmark leg runs
only when its solutions passed the quality check.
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

import torch
from flashinfer_bench import Solution, Trace, TraceSet
from flashinfer_bench.data import save_jsonl_file

import fixed_set

TESTS_DIR = Path(__file__).resolve().parents[1]
PIPELINE_DIR = Path(__file__).resolve().parent
QUALITY_MODULE = TESTS_DIR / "_handout" / "scripts" / "muon_quality.py"
DEFINITION = fixed_set.DEFINITION
BASELINE = "muon_quintic5_baseline"
TIERS = ("L1", "L2", "L3")

VENV_DIR = "/opt/fib-venv"
VENV_PY = f"{VENV_DIR}/bin/python"
CANDIDATE_EXEC = Path(os.environ.get("TASK_INFRA_DIR", "/opt/task_infra")) / "candidate_exec.py"

# The scored protocol; scripts/run_dev.py measures at the same numbers. atol
# turns the benchmark's own comparison against the definition's Newton-Schulz
# reference into a shape, dtype and finiteness check: a gate-passing output
# and the reference both have spectral norm below sqrt(1.95), so no element
# differs by more than 2.8. The quality gates are muon_quality.py's.
PROTOCOL = {
    "timeout_seconds": 900,
    "profile_baseline": False,
    "warmup_runs": 10,
    "iterations": 50,
    "num_trials": 3,
    "atol": 4.0,
    "rtol": 1e-2,
}
# One wall per jailed run: run_leg reads WALL_SEC[name], run_quality reads
# WALL_SEC[f"quality_{name}"], name being "candidate" or "reference". The
# four sum to task.toml's infer_wall_sec = 7000 under the 7200 s kill, and
# the candidate side (600 + 2300) sits under oracle_timeout_sec = 3000.
# Fitted from two full verifier runs on the pinned image, 2026-09-03:
# candidate quality 139.1 / 35.4 s, candidate leg 445.7 / 307.2 s, reference
# quality 396.7 / 249.2 s, reference leg 918.3 / 763.9 s. The reference
# quality run judges the three rungs, one a CuTeDSL kernel with a cold JIT,
# so it carries its own wall.
WALL_SEC = {"candidate": 2300.0, "quality_candidate": 600.0, "quality_reference": 900.0, "reference": 3200.0}


def _import(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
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
    """Write a TraceSet directory the jail can read."""
    (root / "definitions").mkdir()
    (root / "definitions" / f"{DEFINITION}.json").write_text(definition.model_dump_json())
    (root / "workloads").mkdir()
    save_jsonl_file(workloads, root / "workloads" / f"{DEFINITION}.jsonl")
    (root / "solutions").mkdir()
    for index, solution in enumerate(solutions):
        (root / "solutions" / f"{index:02d}.json").write_text(solution.model_dump_json())


def _stage_operands(workloads: list[Trace], directory: Path) -> list[Trace]:
    """Synthesize every case's momentum matrix once, into ``directory``, and point each workload's ``M`` input at its file.

    The same build_case the quality check runs, on the same axes, so the
    benchmark legs time the matrix the quality run judged. Both legs of a run
    read this one directory.
    """
    quality = _import("task_muon_quality", QUALITY_MODULE)
    started = time.monotonic()
    staged = [quality.stage_operand(trace, directory, "cuda:0") for trace in workloads]
    torch.cuda.empty_cache()
    size = sum(path.stat().st_size for path in directory.iterdir())
    print(f"[step_2] operands: {len(staged)} cases, {size / 2**30:.1f} GiB, {time.monotonic() - started:.1f}s", file=sys.stderr)
    return staged


def _jailed(script: Path, definition, workloads, solutions, *, args: tuple, timeout: float, out_name: str, log_path: Path, operands: Path, extra_files: tuple = ()) -> str:
    """Stage a trace set next to ``script`` and run it in the jail, the operand directory bound read-only; returns the output file's text."""
    stage = Path(tempfile.mkdtemp(prefix="task_stage_", dir="/tmp"))
    out_dir = Path(tempfile.mkdtemp(prefix="task_out_", dir="/tmp"))
    os.chmod(stage, 0o755)
    try:
        _stage_trace_set(stage, definition, workloads, solutions)
        (stage / "protocol.json").write_text(json.dumps(PROTOCOL))
        for path in (script, *extra_files):
            shutil.copyfile(path, stage / path.name)
        argv = [VENV_PY, "-I", str(stage / script.name), str(stage), str(out_dir / out_name), *map(str, args)]
        try:
            proc = _import("task_candidate_exec", CANDIDATE_EXEC).run(
                argv,
                artifact_dir=str(stage),
                output_dir=str(out_dir),
                venv_dir=VENV_DIR,
                env=_jail_env(),
                timeout=timeout,
                extra_ro_dirs=[*_venv_base_prefix(), str(operands)],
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


def run_quality(name: str, solutions: list[Solution], definition, workloads, *, operands: Path, traces_dir: Path) -> dict[str, dict]:
    """Run the quality check over the solutions in one jailed run; returns {solution name: {case uuid: verdict}}."""
    started = time.monotonic()
    out = _jailed(
        PIPELINE_DIR / "quality_check.py", definition, workloads, solutions,
        args=(), timeout=WALL_SEC[f"quality_{name}"], out_name="quality.json",
        log_path=traces_dir / f"{name}_quality.log", operands=operands, extra_files=(QUALITY_MODULE,),
    )
    (traces_dir / f"{name}_quality.json").write_text(out, encoding="utf-8")
    names = ", ".join(solution.name for solution in solutions)
    print(f"[step_2] {name} quality: {names}: {time.monotonic() - started:.1f}s", file=sys.stderr)
    return json.loads(out)


def quality_failures(verdicts: dict) -> dict[str, str]:
    """{case uuid: reason} for every case that failed a gate, errored, or answered stale."""
    return {uuid: verdict["reason"] for uuid, verdict in verdicts.items() if not verdict["passed"] or verdict["stale"]}


def run_leg(name: str, solutions: list[Solution], definition, workloads, *, seed: int, operands: Path, traces_dir: Path) -> list[Trace]:
    """Benchmark the leg's solutions in one jailed run, in a seed-shuffled order; save and return the traces."""
    order = list(solutions)
    random.Random(f"{name}:{seed}").shuffle(order)
    started = time.monotonic()
    out = _jailed(
        PIPELINE_DIR / "bench_driver.py", definition, workloads, order,
        args=(seed,), timeout=WALL_SEC[name], out_name="traces.jsonl",
        log_path=traces_dir / f"{name}_bench.log", operands=operands,
    )
    traces = _read_traces(out)
    names = ", ".join(solution.name for solution in order)
    print(f"[step_2] {name} leg: {names}: {time.monotonic() - started:.1f}s", file=sys.stderr)
    save_jsonl_file(traces, traces_dir / f"{name}_traces.jsonl")
    return traces


def run(candidate: Solution, *, seed: int, include_references: bool, traces_dir: Path) -> dict:
    """Judge and measure the candidate (and, for final scoring, the reference rungs)."""
    dataset = TraceSet.from_path(str(TESTS_DIR / "dataset"))
    definition = dataset.definitions[DEFINITION]
    baseline = next(solution for solution in dataset.solutions[DEFINITION] if solution.name == BASELINE)
    operands = Path(tempfile.mkdtemp(prefix="task_operands_", dir="/tmp"))
    os.chmod(operands, 0o755)
    try:
        workloads = _stage_operands(fixed_set.make_workloads(dataset, seed), operands)
        result = {"candidate_name": candidate.name, "workloads": workloads, "candidate_traces": [], "reference_traces": []}
        result["candidate_quality"] = run_quality("candidate", [candidate], definition, workloads, operands=operands, traces_dir=traces_dir)[candidate.name]
        if not quality_failures(result["candidate_quality"]):
            result["candidate_traces"] = run_leg("candidate", [baseline, candidate], definition, workloads, seed=seed, operands=operands, traces_dir=traces_dir)
        if include_references:
            references = [
                Solution.model_validate_json((TESTS_DIR / "_solution" / tier / "solution.json").read_text(encoding="utf-8"))
                for tier in TIERS
            ]
            result["reference_names"] = [solution.name for solution in references]
            result["reference_quality"] = run_quality("reference", references, definition, workloads, operands=operands, traces_dir=traces_dir)
            if not any(quality_failures(verdicts) for verdicts in result["reference_quality"].values()):
                result["reference_traces"] = run_leg("reference", [baseline, *references], definition, workloads, seed=seed, operands=operands, traces_dir=traces_dir)
        return result
    finally:
        shutil.rmtree(operands, ignore_errors=True)
