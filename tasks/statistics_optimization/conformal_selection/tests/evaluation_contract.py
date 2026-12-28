"""Resource allocation and byte bindings for the shared evaluation contract."""
from __future__ import annotations

import hashlib
import ctypes
import json
import os
from pathlib import Path
import resource
import signal


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bind_worker_to_parent(parent_pid: int) -> None:
    """Tear down the entire worker group if its evaluator is cancelled.

    The feedback daemon uses SIGKILL, so the parent cannot run Python cleanup.
    A kernel parent-death signal lets each worker remove its own process group.
    """
    os.setsid()
    def terminate_group(_signum, _frame):
        os.killpg(os.getpid(), signal.SIGKILL)
    signal.signal(signal.SIGTERM, terminate_group)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    if os.getppid() != parent_pid:
        terminate_group(None, None)


def select_resources(spec: dict, ordinal: int = 0, *, parallel: bool = False) -> dict:
    count = spec["execution"]["cpus_per_evaluation"]
    available = sorted(os.sched_getaffinity(0))
    start = ordinal * count if parallel else 0
    selected = available[start:start + count]
    if len(selected) != count:
        raise RuntimeError("insufficient CPUs for a complete independent evaluation")
    os.sched_setaffinity(0, selected)
    return {"cpu_affinity": selected, "exclusive_physical_cpus": False}


def resource_usage() -> dict:
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {"cpu_affinity": sorted(os.sched_getaffinity(0)),
            "exclusive_physical_cpus": False,
            "process_cpu_sec": own.ru_utime + own.ru_stime,
            "reaped_children_cpu_sec": children.ru_utime + children.ru_stime,
            "process_peak_rss_kib": own.ru_maxrss,
            "largest_reaped_child_peak_rss_kib": children.ru_maxrss,
            "numeric_environment": {key: os.environ.get(key) for key in (
                "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "OPENBLAS_CORETYPE", "NPY_DISABLE_CPU_FEATURES")}}


def protocol_binding(tests: Path, spec: dict) -> dict:
    files = {}
    for path in sorted(tests.rglob("*")):
        relative = path.relative_to(tests)
        if (not path.is_file() or any(part in {"_solution", "ladder", "__pycache__", "private"}
                                     for part in relative.parts) or path.name.startswith("test_")):
            continue
        if path.suffix == ".py" or relative.parts[0] == "_handout" or path.name == "test.sh":
            files[relative.as_posix()] = sha256(path)
    for path in sorted((tests / "private").glob("release_panel*.json")):
        files[path.relative_to(tests).as_posix()] = sha256(path)
    infra = Path(os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"))
    for name in ("candidate_exec.py", "loop_test_server.py", "metadata.py"):
        files[f"infra/{name}"] = sha256(infra / name)
    contract = {name: spec[name] for name in (
        "metric", "direction", "ladder_mode", "tie_tolerance", "time_limit_sec",
        "held_out", "scientific_scope", "aggregation", "error_contract", "horizon", "execution")}
    payload = {"files": files, "contract": contract}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return {"sha256": hashlib.sha256(encoded).hexdigest(), **payload}
