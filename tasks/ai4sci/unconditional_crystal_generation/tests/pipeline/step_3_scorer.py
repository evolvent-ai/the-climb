"""Trusted Task-1 adapter for MatterGen's public MLFF benchmark.

The reward-bearing scientific output of this module is exactly one metric:

    frac_novel_unique_stable_structures

The killable worker uses the pinned upstream ``MetricsEvaluator`` and the same
MatterSim relaxation objects/defaults as MatterGen.  The Climb Bench supplies
fixed-N failed-job accounting, deterministic isolation of structure-local
relaxation exceptions, and the process timeout; ``sun_mlff`` remains only a
temporary wire alias for older verifier/signing code.

"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import pickle
import signal
import shutil
import subprocess
import sys
import tempfile
from typing import Any


_TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

_HEALTH_PROBE_SCHEMA = (
    "task.crystalgen_sun.evaluator_health_probe.v3"
)


def framework_root() -> str:
    return os.environ.get("TASK_FRAMEWORK_ROOT", "/opt/task_grader/mattergen")


def _ensure_framework_on_path() -> None:
    root = framework_root()
    if os.path.isdir(root) and root not in sys.path:
        sys.path.insert(0, root)


def _worker_env(gpu: str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    root = framework_root()
    # Never inherit /app (or any other mutable path) into this root worker.
    # The isolated interpreter ignores PYTHONPATH; score_worker inserts only the
    # explicit root-owned framework path after startup.
    env.pop("PYTHONPATH", None)
    env["TASK_FRAMEWORK_ROOT"] = root
    env.setdefault("PROJECT_ROOT", os.path.join(root, "mattergen"))
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        # Prevent 5 concurrent MatterSim GPU relax workers from inheriting the
        # 16-thread DDP training defaults (5x16=80 threads on 64 vCPUs causes
        # severe gVisor futex thrashing and stalls GPU utilization).
        relax_threads = str(max(1, int(os.environ.get("TASK_RELAX_CPU_THREADS", "2"))))
        env["OMP_NUM_THREADS"] = relax_threads
        env["MKL_NUM_THREADS"] = relax_threads
        env["NUMEXPR_NUM_THREADS"] = relax_threads
        env["OPENBLAS_NUM_THREADS"] = "1"
    return env


# ---------------- trusted inputs -------------------------------------------

def resolve_reference_path(pool: str | None = None) -> str:
    pool = pool or os.environ.get("TASK_REFERENCE_POOL", "/inputs/reference_pool")
    if os.path.isfile(pool):
        return pool
    candidate = os.path.join(pool, "reference_hull.gz")
    return candidate if os.path.isfile(candidate) else ""


def resolve_coverage_pool_dir(pool: str | None = None) -> str:
    pool = pool or os.environ.get("TASK_COVERAGE_POOL", "/inputs/coverage_pool")
    if os.path.isfile(pool):
        return os.path.dirname(os.path.abspath(pool))
    return pool if os.path.isdir(pool) else ""


def resolve_coverage_cache_path(pool: str | None = None) -> str:
    pool = pool or os.environ.get("TASK_COVERAGE_POOL", "/inputs/coverage_pool")
    if os.path.isfile(pool):
        return pool
    candidate = os.path.join(pool, "coverage_cache.pkl")
    return candidate if os.path.isfile(candidate) else ""


def load_reference(ref_path: str):
    _ensure_framework_on_path()
    from mattergen.evaluation.reference.reference_dataset_serializer import LMDBGZSerializer

    return LMDBGZSerializer().deserialize(ref_path)


def load_validate_structure(tests_dir: str | None = None):
    tests_dir = tests_dir or _TESTS_DIR
    path = os.path.join(tests_dir, "_handout", "interface.py")
    spec = importlib.util.spec_from_file_location("_task_crystalgen_handout_interface", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load pristine validity gate at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.validate_structure


def parse_structures_json(path: str) -> tuple[list[Any], int]:
    """Parse records independently; malformed records stay in ``n_total``."""
    from pymatgen.core.structure import Structure

    with open(path) as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError("structures.json must contain a JSON list")
    parsed: list[Any] = []
    for record in data:
        try:
            parsed.append(Structure.from_dict(record))
        except Exception:
            continue
    return parsed, len(data)


# ---------------- frozen evaluator profile ---------------------------------

def _evaluation_profile(cfg: dict[str, Any]) -> dict[str, Any]:
    """Materialize every load-bearing evaluator knob passed to the worker."""
    relaxer = cfg.get("relaxer", {}) if isinstance(cfg.get("relaxer"), dict) else {}
    matcher = (cfg.get("structure_matcher", {})
               if isinstance(cfg.get("structure_matcher"), dict) else {})
    profile = {
        "max_relax_steps": int(relaxer.get("max_relax_steps", 200)),
        "fmax_ev_per_angstrom": float(relaxer.get("fmax_ev_per_angstrom", 0.05)),
        "max_natoms_per_batch": int(relaxer.get("max_natoms_per_batch", 512)),
        "device": str(relaxer.get("device", "cuda")),
        "optimizer": str(relaxer.get("optimizer", "FIRE")).upper(),
        "cell_filter": str(relaxer.get("cell_filter", "ExpCellFilter")).upper(),
        "matcher_ltol": float(matcher.get("ltol", 0.2)),
        "matcher_stol": float(matcher.get("stol", 0.3)),
        "matcher_angle_tol": float(matcher.get("angle_tol", 5.0)),
        "stability_threshold_ev_per_atom": float(
            cfg.get("stability_threshold_ev_per_atom", 0.1)
        ),
        "energy_correction_scheme": str(cfg.get("energy_correction_scheme", "MP2020")),
        "expected_reference_entries": int(
            cfg.get("reference_hull", {}).get("expected_entry_count", 845997)
        ),
    }
    if profile["max_relax_steps"] <= 0:
        raise ValueError("max_relax_steps must be positive")
    if profile["max_natoms_per_batch"] <= 0:
        raise ValueError("max_natoms_per_batch must be positive")
    if profile["expected_reference_entries"] <= 0:
        raise ValueError("expected_reference_entries must be positive")
    if not (math.isfinite(profile["fmax_ev_per_angstrom"])
            and profile["fmax_ev_per_angstrom"] > 0):
        raise ValueError("fmax_ev_per_angstrom must be finite and positive")
    for key in ("matcher_ltol", "matcher_stol", "matcher_angle_tol"):
        if not (math.isfinite(profile[key]) and profile[key] >= 0):
            raise ValueError(f"{key} must be finite and non-negative")
    if profile["optimizer"] != "FIRE":
        raise ValueError("the frozen optimizer is FIRE")
    if profile["cell_filter"] != "EXPCELLFILTER":
        raise ValueError("the frozen cell filter is ExpCellFilter")
    return profile


def _official_evaluation_profile(cfg: dict[str, Any]) -> dict[str, Any]:
    """Select only knobs in the public MatterGen MP evaluation protocol."""
    relaxer = cfg.get("relaxer", {}) if isinstance(cfg.get("relaxer"), dict) else {}
    profile = {
        "device": str(relaxer.get("device", "cuda")),
        "stability_threshold_ev_per_atom": float(
            cfg.get("stability_threshold_ev_per_atom", 0.1)
        ),
        "energy_correction_scheme": str(cfg.get("energy_correction_scheme", "MP2020")),
        "expected_reference_entries": int(
            cfg.get("reference_hull", {}).get("expected_entry_count", 845997)
        ),
    }
    if not profile["device"]:
        raise ValueError("device must be non-empty")
    if not math.isclose(
        profile["stability_threshold_ev_per_atom"],
        0.1,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError("MatterGen's public stability threshold is 0.1 eV/atom")
    if profile["energy_correction_scheme"].upper() != "MP2020":
        raise ValueError("MatterGen's public MP benchmark uses MP2020 correction")
    if profile["expected_reference_entries"] <= 0:
        raise ValueError("expected_reference_entries must be positive")
    return profile


# ---------------- worker invocation ----------------------------------------

def _run_score_worker(
    structures: list[Any],
    n_requested: int,
    profile: dict[str, Any],
    *,
    tests_dir: str,
    ref_path: str,
    relaxer_path: str,
    timeout_sec: int,
    gpu: str | None,
    health_probe: bool = False,
) -> dict[str, Any]:
    """Serialize the entire valid headline batch and run the killable worker."""
    temp_dir = tempfile.mkdtemp(prefix="task_sun_mlff_")
    payload_path = os.path.join(temp_dir, "payload.pkl")
    output_path = os.path.join(temp_dir, "metrics.json")
    try:
        payload = {
            "structures": [structure.as_dict() for structure in structures],
            "n_requested": int(n_requested),
            "profile": dict(profile),
            "health_probe": bool(health_probe),
        }
        with open(payload_path, "wb") as handle:
            pickle.dump(payload, handle)
        # Files, rather than PIPEs, let the parent finish even if a descendant
        # retains stdout/stderr after the worker exits. The entrypoint's
        # independent subreaper also collects descendants in other sessions.
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            process = subprocess.Popen(
                [sys.executable, "-I", os.path.join(tests_dir, "score_worker.py"),
                 payload_path, ref_path, relaxer_path, output_path],
                stdout=stdout,
                stderr=stderr,
                # The reference LMDB is decompressed (~3.8 GB) into a mkdtemp()
                # directory that is removed only by a finalizer; a killed worker
                # never runs it. Keep that copy inside temp_dir, removed below.
                # The worker exits with this process (see its parent binding).
                env={**_worker_env(gpu), "TMPDIR": temp_dir,
                     "TASK_SCORE_PARENT_PID": str(os.getpid())},
                start_new_session=(os.name == "posix"),
            )
            try:
                process.wait(timeout=int(timeout_sec))
            except subprocess.TimeoutExpired:
                for sig in (signal.SIGTERM, signal.SIGKILL):
                    try:
                        if os.name == "posix":
                            os.killpg(process.pid, sig)
                        else:
                            process.send_signal(sig)
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=5.0)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                return {
                    "_error": f"S.U.N._MLFF scoring timed out after {timeout_sec}s",
                    "_timed_out": True,
                }
            end = stderr.seek(0, os.SEEK_END)
            stderr.seek(max(0, end - 500))
            stderr_text = stderr.read(500).decode("utf-8", "replace")
        if not os.path.isfile(output_path):
            tail = stderr_text[-500:]
            return {"_error": f"worker produced no output (exit={process.returncode}): {tail}"}
        with open(output_path) as handle:
            result = json.load(handle)
        if process.returncode != 0 and not result.get("_error"):
            result["_error"] = f"worker exited {process.returncode}"
        return result
    except Exception as exc:
        return {"_error": f"worker invocation failed: {type(exc).__name__}: {exc}"}
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def run_evaluator_healthcheck(
    cfg: dict[str, Any],
    *,
    tests_dir: str,
    ref_path: str,
    relaxer_path: str,
    gpu: str | None = None,
) -> dict[str, Any]:
    """Exercise one bounded CUDA optimizer step and the MP2020 hull path.

    Hash checks alone cannot detect a runtime-incompatible LMDB, CUDA stack or
    checkpoint.  The fixed conventional Si/NaCl cells make the trusted worker
    load the complete reference and potential, obtain finite MLFF energy,
    forces and stress, complete one real ``BatchRelaxer.step_batch`` optimizer
    step, and send both results through MP2020 correction/convex-hull
    evaluation.  This is deliberately *not* a scientific convergence claim.
    """
    from pymatgen.core import Lattice, Structure

    fixtures = [
        Structure(
            Lattice.cubic(5.43),
            ["Si"] * 8,
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.5, 0.5],
                [0.5, 0.0, 0.5],
                [0.5, 0.5, 0.0],
                [0.25, 0.25, 0.25],
                [0.25, 0.75, 0.75],
                [0.75, 0.25, 0.75],
                [0.75, 0.75, 0.25],
            ],
        ),
        Structure(
            Lattice.cubic(5.64),
            ["Na"] * 4 + ["Cl"] * 4,
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.5, 0.5],
                [0.5, 0.0, 0.5],
                [0.5, 0.5, 0.0],
                [0.5, 0.0, 0.0],
                [0.0, 0.5, 0.0],
                [0.0, 0.0, 0.5],
                [0.5, 0.5, 0.5],
            ],
        ),
    ]
    profile = _evaluation_profile(cfg)
    timeout = int(cfg.get("asset_health_timeout_sec", 1200))
    if timeout <= 0:
        raise ValueError("asset_health_timeout_sec must be positive")
    if gpu is None:
        hardware = cfg.get("hardware")
        if (
            not isinstance(hardware, dict)
            or isinstance(hardware.get("gpus"), bool)
            or hardware.get("gpus") != 4
        ):
            raise ValueError(
                "live evaluator healthcheck requires spec.hardware.gpus == 4"
            )
        expected_cuda_device_count = 4
    else:
        # The asset-health builder deliberately isolates one declared device at
        # a time.  Its worker must therefore see exactly that single device even
        # though a live verifier healthcheck sees the complete four-GPU lease.
        expected_cuda_device_count = 1
    result = _run_score_worker(
        fixtures,
        len(fixtures),
        profile,
        tests_dir=tests_dir,
        ref_path=ref_path,
        relaxer_path=relaxer_path,
        timeout_sec=timeout,
        gpu=gpu,
        health_probe=True,
    )
    if not isinstance(result, dict) or result.get("_error"):
        raise RuntimeError(
            "trusted evaluator health fixture failed: "
            f"{(result or {}).get('_error', 'worker returned no metrics')}"
        )
    expected_counts = {
        "n_requested": 2,
        "n_parsed": 2,
        "force_batch_steps": 1,
        "optimizer_steps_completed": 2,
        "finite_energy_count": 2,
        "finite_force_count": 2,
        "finite_stress_count": 2,
        "hull_evaluated_count": 2,
        "finite_hull_count": 2,
    }
    try:
        observed_counts = {
            field: int(result.get(field, -1)) for field in expected_counts
        }
        cuda_device_count = int(result.get("cuda_device_count", -1))
        cuda_current_device = int(result.get("cuda_current_device", -1))
        cuda_peak_memory = int(result.get("cuda_peak_memory_bytes", -1))
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError("health fixture returned malformed probe accounting") from exc
    profile_used = result.get("profile_used")
    cuda_name = result.get("cuda_device_name")
    cuda_capability = result.get("cuda_compute_capability")
    capability_valid = (
        isinstance(cuda_capability, list)
        and len(cuda_capability) == 2
        and all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in cuda_capability
        )
        and cuda_capability[0] >= 1
        and cuda_capability[1] >= 0
    )
    if (
        result.get("probe_schema") != _HEALTH_PROBE_SCHEMA
        or observed_counts != expected_counts
        or result.get("cuda_available") is not True
        or cuda_device_count != expected_cuda_device_count
        or cuda_current_device != 0
        or not isinstance(cuda_name, str)
        or not cuda_name.strip()
        or not capability_valid
        or cuda_peak_memory <= 0
        or result.get("energy_correction_scheme") != "MP2020"
        or result.get("convergence_required") is not False
        or not isinstance(profile_used, dict)
        or profile_used.get("device") != "cuda"
    ):
        raise RuntimeError(
            "health fixture must complete the exact finite CUDA force/optimizer/"
            "MP2020-hull contract"
        )
    return result


def _zero_score(
    n_requested: int = 0,
    n_valid: int = 0,
    *,
    correctness: int = 0,
    error: str = "",
    infrastructure_error: int = 0,
) -> dict[str, Any]:
    return {
        # MatterGen's public benchmark key names are emitted verbatim in the task
        # flat wire format.  MatterGen's saved notebook JSON additionally nests
        # each value with a description, so conversion is required before using
        # that notebook. ``sun_mlff`` and the shorter rate names remain legacy
        # The Climb Bench aliases.
        "frac_novel_unique_stable_structures": 0.0,
        "frac_stable_structures": 0.0,
        "frac_unique_structures": 0.0,
        "frac_novel_structures": 0.0,
        "frac_successful_jobs": 0.0,
        "avg_energy_above_hull_per_atom": float("inf"),
        "avg_rmsd_from_relaxation": float("inf"),
        "sun_mlff": 0.0,
        "stable_rate": 0.0,
        "unique_rate": 0.0,
        "novel_rate": 0.0,
        "strict_singleton_unique_rate": 0.0,
        "sun_count": 0.0,
        "stable_count": 0.0,
        "unique_count": 0.0,
        "novel_count": 0.0,
        "strict_singleton_count": 0.0,
        "rmsd_defined_n": 0,
        "rmsd_defined_rate": 0.0,
        "rmsd_mean": float("inf"),
        "rmsd_median": float("inf"),
        "rmsd_p90": float("inf"),
        "n_requested": int(n_requested),
        "n_total": int(n_requested),
        "n_valid": int(n_valid),
        "n_missing_or_invalid": max(0, int(n_requested) - int(n_valid)),
        "n_failed_jobs": int(n_requested),
        "n_relax_success": 0,
        "n_relax_failed": int(n_valid),
        "correctness": int(correctness),
        "infrastructure_error": int(bool(infrastructure_error)),
        "error": error,
    }


def failed_score(n_total: int = 0, n_valid: int = 0, err: str = "") -> dict[str, Any]:
    """Compatibility entrypoint used by the verifier's fail-closed paths."""
    return _zero_score(n_total, n_valid, correctness=0, error=err)


def _finite_stat(metrics: dict[str, Any], key: str) -> float:
    try:
        value = float(metrics.get(key))
    except (TypeError, ValueError):
        return float("inf")
    return value if math.isfinite(value) else float("inf")


def _rate(count: float, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return max(0.0, min(1.0, float(count) / float(denominator)))


def score_structures(
    structs: list[Any],
    reference,
    ref_stats,
    cfg: dict[str, Any],
    shuffle_seed: int = 0,
    tests_dir: str | None = None,
    ref_path: str = "",
    relaxer_path: str = "",
    gpu: str | None = None,
    n_requested: int | None = None,
) -> dict[str, Any]:
    """Score one unconditional headline batch with a fixed denominator.

    ``structs`` contains the validity-passing structures. ``n_requested`` is the
    original requested batch size and must be supplied by the verifier so that
    missing/invalid records remain zero-valued denominator slots.  The optional
    default to ``len(structs)`` is retained only for direct library callers;
    both formal entry points always provide the requested denominator.

    ``shuffle_seed`` and ``ref_stats`` are accepted for call-site compatibility
    but intentionally unused: there is no hidden subset and no dashboard metric
    in the headline path.
    """
    del reference, ref_stats, shuffle_seed
    tests_dir = tests_dir or _TESTS_DIR
    denominator = len(structs) if n_requested is None else max(0, int(n_requested))
    if denominator <= 0:
        return _zero_score(0, 0, correctness=1)

    # Extra records cannot improve a fixed-N task.  Normal operation truncates
    # before validation so this is only defensive compatibility behavior.
    headline_structures = list(structs)[:denominator]
    if not headline_structures:
        return _zero_score(denominator, 0, correctness=1)

    try:
        profile = _official_evaluation_profile(cfg)
    except Exception as exc:
        return _zero_score(
            denominator, len(headline_structures), correctness=0,
            error=f"invalid evaluator profile: {type(exc).__name__}: {exc}",
            infrastructure_error=1,
        )

    worker_metrics = _run_score_worker(
        headline_structures,
        denominator,
        profile,
        tests_dir=tests_dir,
        ref_path=ref_path,
        relaxer_path=relaxer_path,
        timeout_sec=int(cfg.get("per_artifact_score_timeout_sec", 1200)),
        gpu=gpu,
    )
    if not worker_metrics or worker_metrics.get("_error"):
        # A timeout means this submission's structures could not be relaxed inside
        # the wall -- an outcome the submission owns, and a scoreable one. Calling
        # it infrastructure discarded the run instead of scoring it, told the agent
        # the failure was not its own, and cost it a feedback call with nothing in
        # return. Everything else here (a missing asset, a crashed worker) really
        # is the grader's fault and still fails closed.
        timed_out = bool((worker_metrics or {}).get("_timed_out"))
        return _zero_score(
            denominator, len(headline_structures), correctness=0,
            error=str((worker_metrics or {}).get("_error", "worker returned no metrics")),
            infrastructure_error=0 if timed_out else 1,
        )

    official_metrics = worker_metrics.get("official_metrics")
    if not isinstance(official_metrics, dict):
        return _zero_score(
            denominator,
            len(headline_structures),
            correctness=0,
            error="worker omitted MatterGen official_metrics",
            infrastructure_error=1,
        )

    def official_rate(name: str, *, required: bool = False) -> float:
        try:
            value = float(official_metrics.get(name))
        except (TypeError, ValueError):
            if required:
                raise ValueError(f"official MatterGen metric {name} is absent")
            return 0.0
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            if required:
                raise ValueError(f"official MatterGen metric {name} is invalid")
            return 0.0
        return value

    try:
        headline = official_rate(
            "frac_novel_unique_stable_structures", required=True
        )
        stable_rate = official_rate("frac_stable_structures", required=True)
        unique_rate = official_rate("frac_unique_structures", required=True)
        novel_rate = official_rate("frac_novel_structures", required=True)
        successful_rate = official_rate("frac_successful_jobs", required=True)
    except ValueError as exc:
        return _zero_score(
            denominator,
            len(headline_structures),
            correctness=0,
            error=str(exc),
            infrastructure_error=1,
        )
    for diagnostic_key in (
        "avg_rmsd_from_relaxation",
        "avg_energy_above_hull_per_atom",
    ):
        if diagnostic_key not in official_metrics:
            return _zero_score(
                denominator,
                len(headline_structures),
                correctness=0,
                error=f"official MatterGen metric {diagnostic_key} is absent",
                infrastructure_error=1,
            )

    def count(name: str, maximum: int = denominator) -> float:
        try:
            value = float(worker_metrics.get(name, 0.0))
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(float(maximum), value)) if math.isfinite(value) else 0.0

    sun_count = count("sun_count")
    stable_count = count("stable_count")
    try:
        n_relax_success = max(
            0, min(denominator, int(worker_metrics.get("n_relax_success", 0)))
        )
    except (TypeError, ValueError):
        n_relax_success = 0
    try:
        n_failed_jobs = int(worker_metrics.get("n_failed_jobs"))
    except (TypeError, ValueError):
        n_failed_jobs = -1
    expected_failed_jobs = denominator - n_relax_success
    if (
        n_failed_jobs != expected_failed_jobs
        or not math.isclose(
            successful_rate,
            _rate(n_relax_success, denominator),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    ):
        return _zero_score(
            denominator,
            len(headline_structures),
            correctness=0,
            error="MatterGen successful-job accounting is inconsistent",
            infrastructure_error=1,
        )
    unique_count = count("unique_count", n_relax_success)
    novel_count = count("novel_count", n_relax_success)
    singleton_count = count("strict_singleton_count")
    try:
        rmsd_defined_n = max(0, min(denominator, int(worker_metrics.get("rmsd_defined_n", 0))))
    except (TypeError, ValueError):
        rmsd_defined_n = 0

    rmsd_mean = _finite_stat(official_metrics, "avg_rmsd_from_relaxation")

    result = dict(official_metrics)
    result.update({
        # The canonical metric is the exact upstream aggregate.  Fixed-N is
        # already encoded by ``n_failed_jobs`` inside MetricsEvaluator.
        "frac_novel_unique_stable_structures": headline,
        # Backward-compatible task aliases used by signing and reward code.
        "sun_mlff": headline,
        "stable_rate": stable_rate,
        "unique_rate": unique_rate,
        "novel_rate": novel_rate,
        "strict_singleton_unique_rate": _rate(singleton_count, denominator),
        "sun_count": sun_count,
        "stable_count": stable_count,
        "unique_count": unique_count,
        "novel_count": novel_count,
        "strict_singleton_count": singleton_count,
        "rmsd_defined_n": rmsd_defined_n,
        "rmsd_defined_rate": _rate(rmsd_defined_n, denominator),
        "rmsd_mean": rmsd_mean,
        "rmsd_median": _finite_stat(worker_metrics, "rmsd_median"),
        "rmsd_p90": _finite_stat(worker_metrics, "rmsd_p90"),
        "mean_energy_above_hull_per_atom": _finite_stat(
            official_metrics, "avg_energy_above_hull_per_atom"
        ),
        "n_requested": denominator,
        "n_total": denominator,
        "n_valid": len(headline_structures),
        "n_missing_or_invalid": int(
            worker_metrics.get(
                "n_missing_or_invalid",
                max(0, denominator - len(headline_structures)),
            )
            or 0
        ),
        "n_relax_success": n_relax_success,
        "n_relax_failed": int(worker_metrics.get("n_relax_failed", 0) or 0),
        "n_failed_jobs": n_failed_jobs,
        "n_unscorable_missing_terminal": int(
            worker_metrics.get("n_unscorable_missing_terminal", 0) or 0
        ),
        "n_hull_failed": int(worker_metrics.get("n_hull_failed", 0) or 0),
        "correctness": 1,
        "infrastructure_error": 0,
        "error": "",
    })
    return result


def _run_worker_command(
    argv: list[str],
    *,
    temp_dir: str,
    output_path: str,
    timeout_sec: int,
    gpu: str | None,
    timeout_label: str,
) -> dict[str, Any]:
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        process = subprocess.Popen(
            argv,
            stdout=stdout,
            stderr=stderr,
            env={
                **_worker_env(gpu),
                "TMPDIR": temp_dir,
                "TASK_SCORE_PARENT_PID": str(os.getpid()),
            },
            start_new_session=(os.name == "posix"),
        )
        try:
            process.wait(timeout=max(1, int(timeout_sec)))
        except subprocess.TimeoutExpired:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    if os.name == "posix":
                        os.killpg(process.pid, sig)
                    else:
                        process.send_signal(sig)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=5.0)
                    break
                except subprocess.TimeoutExpired:
                    pass
            return {
                "_error": f"{timeout_label} timed out after {timeout_sec}s",
                "_timed_out": True,
            }
        end = stderr.seek(0, os.SEEK_END)
        stderr.seek(max(0, end - 500))
        stderr_text = stderr.read(500).decode("utf-8", "replace")
    if not os.path.isfile(output_path):
        tail = stderr_text[-500:]
        return {"_error": f"worker produced no output (exit={process.returncode}): {tail}"}
    with open(output_path, encoding="utf-8") as handle:
        result = json.load(handle)
    if process.returncode != 0 and not result.get("_error"):
        result["_error"] = f"worker exited {process.returncode}"
    return result


def relax_structures_batch(
    structs: list[Any],
    n_requested: int,
    cfg: dict[str, Any],
    *,
    out_pickle: str,
    tests_dir: str | None = None,
    relaxer_path: str = "",
    gpu: str | None = None,
    timeout_sec: int | None = None,
) -> dict[str, Any]:
    """Relax one seed batch on GPU without loading the 873 MB LMDB reference hull."""
    tests_dir = tests_dir or _TESTS_DIR
    denominator = max(0, int(n_requested))
    valid_structs = list(structs)[:denominator]
    try:
        profile = _official_evaluation_profile(cfg)
    except Exception as exc:
        return {
            "ok": False,
            "infrastructure_error": 1,
            "timed_out": False,
            "error": f"invalid evaluator profile: {type(exc).__name__}: {exc}",
        }
    if not valid_structs:
        empty_record = {
            "n_requested": denominator,
            "n_parsed": 0,
            "n_missing_or_invalid": denominator,
            "n_relax_success": 0,
            "n_relax_failed": 0,
            "n_failed_jobs": denominator,
            "profile_used": dict(profile),
            "originals": [],
            "relaxed": [],
            "energies": [],
        }
        os.makedirs(os.path.dirname(os.path.abspath(out_pickle)), exist_ok=True)
        with open(out_pickle, "wb") as handle:
            pickle.dump(empty_record, handle, protocol=4)
        return {
            "ok": True,
            "infrastructure_error": 0,
            "timed_out": False,
            "n_requested": denominator,
            "n_parsed": 0,
            "n_relax_success": 0,
            "n_relax_failed": 0,
            "n_failed_jobs": denominator,
            "out_pickle": out_pickle,
            "error": "",
        }
    temp_dir = tempfile.mkdtemp(prefix="task_sun_mlff_")
    payload_path = os.path.join(temp_dir, "relax_payload.pkl")
    output_path = os.path.join(temp_dir, "relax_status.json")
    try:
        os.makedirs(os.path.dirname(os.path.abspath(out_pickle)), exist_ok=True)
        with open(payload_path, "wb") as handle:
            pickle.dump(
                {
                    "structures": [s.as_dict() for s in valid_structs],
                    "n_requested": denominator,
                    "profile": dict(profile),
                },
                handle,
                protocol=4,
            )
        wall = int(
            timeout_sec
            if timeout_sec is not None
            else cfg.get("per_artifact_score_timeout_sec", 1200)
        )
        raw = _run_worker_command(
            [
                sys.executable,
                "-I",
                os.path.join(tests_dir, "score_worker.py"),
                "--mode",
                "relax",
                payload_path,
                relaxer_path,
                out_pickle,
                output_path,
            ],
            temp_dir=temp_dir,
            output_path=output_path,
            timeout_sec=wall,
            gpu=gpu,
            timeout_label="MatterSim relaxation",
        )
        if not raw or raw.get("_error") or not os.path.isfile(out_pickle):
            timed_out = bool((raw or {}).get("_timed_out"))
            return {
                "ok": False,
                "infrastructure_error": 0 if timed_out else 1,
                "timed_out": timed_out,
                "error": str((raw or {}).get("_error", "relax worker produced no pickle")),
            }
        return {
            "ok": True,
            "infrastructure_error": 0,
            "timed_out": False,
            "n_requested": int(raw.get("n_requested", denominator)),
            "n_parsed": int(raw.get("n_parsed", len(valid_structs))),
            "n_relax_success": int(raw.get("n_relax_success", 0)),
            "n_relax_failed": int(raw.get("n_relax_failed", 0)),
            "n_failed_jobs": int(raw.get("n_failed_jobs", denominator)),
            "out_pickle": out_pickle,
            "error": "",
        }
    except Exception as exc:
        return {
            "ok": False,
            "infrastructure_error": 1,
            "timed_out": False,
            "error": f"relax worker invocation failed: {type(exc).__name__}: {exc}",
        }
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def aggregate_panel_results(
    relaxed_seed_files: list[str],
    n_requested_total: int,
    n_returned_total: int,
    n_valid_total: int,
    cfg: dict[str, Any],
    *,
    tests_dir: str | None = None,
    ref_path: str = "",
    coverage_cache_path: str = "",
    coverage_split: str = "test",
    timeout_sec: int | None = None,
) -> dict[str, Any]:
    """Run single-process joint 5,120 hull + prototype + distribution aggregation."""
    tests_dir = tests_dir or _TESTS_DIR
    denom = max(0, int(n_requested_total))
    base_zero = _zero_score(denom, n_valid_total, correctness=0)
    base_zero.update({
        "effective_novel_prototypes": 0.0,
        "sun_proto_cov": 0.0,
        "sun_proto_rate": 0.0,
        "cov_r": 0.0,
        "jsd_element": 1.0,
        "element_balance": 0.0,
        "unique_elements": 0,
        "n_passed": 0,
        "n_unique_novel_proto": 0,
        "nov_up_count": 0,
        "joint_sun": 0.0,
        "legacy_sun_mean": 0.0,
        "per_seed_legacy_sun": [0.0] * len(relaxed_seed_files),
        "cross_seed_dup_rate": 0.0,
        "coverage_split": str(coverage_split),
        "n_total": int(n_returned_total),
        "n_valid": int(n_valid_total),
        "marginals": {},
    })
    if denom <= 0 or not relaxed_seed_files:
        base_zero["correctness"] = 1 if denom == 0 else 0
        return base_zero
    if not coverage_cache_path or not os.path.isfile(coverage_cache_path):
        base_zero["infrastructure_error"] = 1
        base_zero["error"] = f"coverage cache missing: {coverage_cache_path}"
        return base_zero
    try:
        profile = _official_evaluation_profile(cfg)
    except Exception as exc:
        base_zero["infrastructure_error"] = 1
        base_zero["error"] = f"invalid evaluator profile: {type(exc).__name__}: {exc}"
        return base_zero

    score_cfg = cfg.get("score", {}) if isinstance(cfg.get("score"), dict) else {}
    temp_dir = tempfile.mkdtemp(prefix="task_sun_mlff_")
    payload_path = os.path.join(temp_dir, "aggregate_payload.pkl")
    output_path = os.path.join(temp_dir, "aggregate_metrics.json")
    try:
        with open(payload_path, "wb") as handle:
            pickle.dump(
                {
                    "relaxed_seed_files": list(relaxed_seed_files),
                    "coverage_split": str(coverage_split),
                    "profile": dict(profile),
                    "cov_r_comp_cutoff": float(score_cfg.get("cov_r_comp_cutoff", 3.5)),
                    "cov_r_struct_cutoff": float(score_cfg.get("cov_r_struct_cutoff", 4.0)),
                    "prototype_symprec": float(score_cfg.get("prototype_symprec", 0.1)),
                },
                handle,
                protocol=4,
            )
        wall = int(
            timeout_sec
            if timeout_sec is not None
            else cfg.get("per_artifact_score_timeout_sec", 3600)
        )
        raw = _run_worker_command(
            [
                sys.executable,
                "-I",
                os.path.join(tests_dir, "score_worker.py"),
                "--mode",
                "aggregate",
                payload_path,
                ref_path,
                coverage_cache_path,
                output_path,
            ],
            temp_dir=temp_dir,
            output_path=output_path,
            timeout_sec=wall,
            gpu="",
            timeout_label="Joint panel aggregation",
        )
        if not raw or raw.get("_error"):
            timed_out = bool((raw or {}).get("_timed_out"))
            base_zero["infrastructure_error"] = 0 if timed_out else 1
            base_zero["error"] = str((raw or {}).get("_error", "aggregate worker failed"))
            return base_zero

        n_eff = float(raw.get("effective_novel_prototypes"))
        if not math.isfinite(n_eff) or not (0.0 <= n_eff <= float(denom)):
            base_zero["infrastructure_error"] = 1
            base_zero["error"] = f"invalid effective_novel_prototypes value: {n_eff!r}"
            return base_zero
        n_relax_success = max(0, min(denom, int(raw.get("n_relax_success", 0))))
        rmsd_defined_n = max(0, min(denom, int(raw.get("rmsd_defined_n", 0))))
        joint_sun = float(raw.get("joint_sun", 0.0))
        legacy_sun_mean = float(raw.get("legacy_sun_mean", 0.0))
        out = dict(base_zero)
        out.update({
            "effective_novel_prototypes": n_eff,
            "sun_proto_cov": float(raw.get("sun_proto_cov", n_eff / float(denom))),
            "sun_proto_rate": float(raw.get("sun_proto_rate", 0.0)),
            "cov_r": float(raw.get("cov_r", 0.0)),
            "jsd_element": float(raw.get("jsd_element", 1.0)),
            "element_balance": float(raw.get("element_balance", 0.0)),
            "unique_elements": int(raw.get("unique_elements", 0)),
            "n_passed": int(raw.get("n_passed", 0)),
            "n_unique_novel_proto": int(raw.get("n_unique_novel_proto", 0)),
            "nov_up_count": int(raw.get("nov_up_count", 0)),
            "joint_sun": joint_sun,
            "legacy_sun_mean": legacy_sun_mean,
            "per_seed_legacy_sun": [float(v) for v in (raw.get("per_seed_legacy_sun") or [])],
            "cross_seed_dup_rate": float(raw.get("cross_seed_dup_rate", 0.0)),
            "per_seed_unique_sum": int(raw.get("per_seed_unique_sum", 0)),
            "frac_novel_unique_stable_structures": joint_sun,
            "sun_mlff": legacy_sun_mean,
            "stable_rate": float(raw.get("stable_rate", 0.0)),
            "unique_rate": float(raw.get("unique_rate", 0.0)),
            "novel_rate": float(raw.get("novel_rate", 0.0)),
            "frac_successful_jobs": _rate(n_relax_success, denom),
            "sun_count": float(raw.get("sun_count", 0)),
            "stable_count": float(raw.get("stable_count", 0)),
            "unique_count": float(raw.get("unique_count", 0)),
            "novel_count": float(raw.get("novel_count", 0)),
            "rmsd_defined_n": rmsd_defined_n,
            "rmsd_defined_rate": _rate(rmsd_defined_n, denom),
            "rmsd_skipped_extreme_aspect": int(raw.get("rmsd_skipped_extreme_aspect", 0)),
            "extreme_aspect_excluded_count": int(raw.get("extreme_aspect_excluded_count", 0)),
            "rmsd_mean": _finite_stat(raw, "avg_rmsd_from_relaxation"),
            "rmsd_median": _finite_stat(raw, "rmsd_median"),
            "rmsd_p90": _finite_stat(raw, "rmsd_p90"),
            "mean_energy_above_hull_per_atom": _finite_stat(raw, "avg_energy_above_hull_per_atom"),
            "n_requested": denom,
            "n_total": int(n_returned_total),
            "n_valid": int(n_valid_total),
            "n_missing_or_invalid": max(0, denom - int(n_valid_total)),
            "n_relax_success": n_relax_success,
            "n_relax_failed": int(raw.get("n_relax_failed", 0)),
            "n_failed_jobs": denom - n_relax_success,
            "coverage_split": str(coverage_split),
            "marginals": dict(raw.get("marginals") or {}),
            "correctness": 1,
            "infrastructure_error": 0,
            "error": "",
        })
        return out
    except Exception as exc:
        base_zero["infrastructure_error"] = 1
        base_zero["error"] = f"aggregate worker invocation failed: {type(exc).__name__}: {exc}"
        return base_zero
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
