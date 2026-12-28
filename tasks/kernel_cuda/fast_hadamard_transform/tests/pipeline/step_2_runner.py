"""Measure solutions with the flashinfer-bench benchmark, run inside the candidate jail.

Each leg stages a trace-set directory (definition, the 88 workloads, the
leg's solutions) and runs ``bench_driver.py`` over it through candidate_exec.
The candidate leg holds the Dao baseline and the candidate; the reference leg
holds the baseline, the starter and the L2/L3 rungs, so every speedup divides
by a baseline timed in the same run. The task's own correctness checks
(``scripts/fht_checks.py``) are a second jailed run over the candidate alone.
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
BASELINE = "task-fht-l1-dao"
STARTER = "fht_baseline"
TIERS = ("L1", "L2", "L3")

VENV_DIR = "/opt/fib-venv"
VENV_PY = f"{VENV_DIR}/bin/python"
CANDIDATE_EXEC = Path(os.environ.get("TASK_INFRA_DIR", "/opt/task_infra")) / "candidate_exec.py"
# The compiled upstream packages the L1 and L2 wrappers import from this path,
# bound read-only into the leg that needs them: Dao into both legs, because
# the baseline links against it; HadaCore into the reference leg only.
VENDOR_DIR = Path("/opt/task_grader/vendor")
VENDOR = {"candidate": ("dao",), "reference": ("dao", "hadacore")}

# The scored protocol; scripts/run_dev.py measures at the same numbers.
PROTOCOL = {
    "timeout_seconds": 900,
    "profile_baseline": False,
    "warmup_runs": 10,
    "iterations": 50,
    "num_trials": 3,
    "atol": 5e-2,
    "rtol": 1e-2,
}
# The candidate wall covers the benchmark run and the checks run together;
# the two walls sum to [budgets].infer_wall_sec.
WALL_SEC = {"candidate": 2300.0, "reference": 4700.0}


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
    """Write a TraceSet directory the jail can read."""
    (root / "definitions").mkdir()
    (root / "definitions" / f"{DEFINITION}.json").write_text(definition.model_dump_json())
    (root / "workloads").mkdir()
    save_jsonl_file(workloads, root / "workloads" / f"{DEFINITION}.jsonl")
    (root / "solutions").mkdir()
    for index, solution in enumerate(solutions):
        (root / "solutions" / f"{index:02d}.json").write_text(solution.model_dump_json())


def _jailed(script: Path, definition, workloads, solutions, *, seed: int, timeout: float,
            out_name: str, log_path: Path, vendor: tuple[str, ...] = ()) -> str:
    """Stage a trace set next to ``script`` and run it in the jail; returns the output file's text."""
    stage = Path(tempfile.mkdtemp(prefix="task_stage_", dir="/tmp"))
    out_dir = Path(tempfile.mkdtemp(prefix="task_out_", dir="/tmp"))
    os.chmod(stage, 0o755)
    try:
        _stage_trace_set(stage, definition, workloads, solutions)
        (stage / "protocol.json").write_text(json.dumps(PROTOCOL))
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
                extra_ro_dirs=_venv_base_prefix() + [str(VENDOR_DIR / name) for name in vendor],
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


def run_leg(name: str, solutions: list[Solution], definition, workloads, *, seed: int,
            deadline: float, traces_dir: Path) -> list[Trace]:
    """Benchmark the leg's solutions in one run, in a seed-shuffled order; save and return the traces."""
    order = list(solutions)
    random.Random(f"{name}:{seed}").shuffle(order)
    started = time.monotonic()
    out = _jailed(
        PIPELINE_DIR / "bench_driver.py", definition, workloads, order,
        seed=seed, timeout=max(1.0, deadline - started), out_name="traces.jsonl",
        log_path=traces_dir / f"{name}_bench.log", vendor=VENDOR[name],
    )
    traces = [Trace.model_validate_json(line) for line in out.splitlines() if line.strip()]
    save_jsonl_file(traces, traces_dir / f"{name}_traces.jsonl")
    names = ", ".join(solution.name for solution in order)
    print(f"[step_2] {name} leg: {names}: {time.monotonic() - started:.1f}s", file=sys.stderr)
    return traces


def run_checks(candidate: Solution, definition, workloads, *, seed: int, deadline: float, traces_dir: Path) -> dict:
    """Run scripts/fht_checks.py over the candidate alone, in the candidate leg's jail; returns {workload uuid: verdict}."""
    out = _jailed(
        TESTS_DIR / "_handout" / "scripts" / "fht_checks.py", definition, workloads, [candidate],
        seed=seed, timeout=max(1.0, deadline - time.monotonic()), out_name="checks.json",
        log_path=traces_dir / "candidate_checks.log", vendor=VENDOR["candidate"],
    )
    (traces_dir / "candidate_checks.json").write_text(out, encoding="utf-8")
    return json.loads(out)


def _all_passed(traces: list[Trace], name: str) -> bool:
    rows = [trace for trace in traces if trace.solution == name]
    return bool(rows) and all(trace.evaluation.status == EvaluationStatus.PASSED for trace in rows)


def run(candidate: Solution, *, seed: int, include_references: bool, traces_dir: Path) -> dict:
    """Measure the candidate leg (and the reference leg for final scoring)."""
    dataset = TraceSet.from_path(str(TESTS_DIR / "dataset"))
    definition = dataset.definitions[DEFINITION]
    workloads = fixed_set.make_workloads(dataset)
    by_name = {solution.name: solution for solution in dataset.solutions[DEFINITION]}
    baseline, starter = by_name[BASELINE], by_name[STARTER]
    result = {"candidate_name": candidate.name, "starter_name": STARTER, "workloads": workloads, "checks": {}}
    deadline = time.monotonic() + WALL_SEC["candidate"]
    result["candidate_traces"] = run_leg(
        "candidate", [baseline, candidate], definition, workloads,
        seed=seed, deadline=deadline, traces_dir=traces_dir,
    )
    if _all_passed(result["candidate_traces"], candidate.name):
        result["checks"] = run_checks(
            candidate, definition, workloads, seed=seed, deadline=deadline, traces_dir=traces_dir
        )
    if include_references:
        rungs = [
            Solution.model_validate_json((TESTS_DIR / "_solution" / tier / "solution.json").read_text(encoding="utf-8"))
            for tier in TIERS
        ]
        result["reference_names"] = [rung.name for rung in rungs]
        solutions = [baseline, starter, *[rung for rung in rungs if rung.name != BASELINE]]
        result["reference_traces"] = run_leg(
            "reference", solutions, definition, workloads,
            seed=seed, deadline=time.monotonic() + WALL_SEC["reference"], traces_dir=traces_dir,
        )
    return result
