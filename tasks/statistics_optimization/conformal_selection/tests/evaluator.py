"""One complete candidate evaluation, shared by loop-test and final verification."""

from __future__ import annotations

import functools
import hashlib
import json
import os
from pathlib import Path
import signal
import stat
import sys
import tarfile
import time

# Set these before importing the scientific stack. Small independent datasets
# run on sixteen workers instead of oversubscribing BLAS inside each dataset.
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  NUMEXPR_NUM_THREADS="1", OPENBLAS_CORETYPE="Haswell",
                  NPY_DISABLE_CPU_FEATURES="AVX512F,AVX2,FMA3")

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"))

import evaluation_contract as runtime
import final_panel
import hidden_generator
import panel_runner
from pipeline import step_1_submission as submission
from pipeline.step_3_scorer import score_suite

WALL_SEC = 6900.0
PINNED_PYTHON = "/opt/frontierstats-venv/bin/python"


class EvaluationExpired(BaseException):
    pass


def bounded(function):
    @functools.wraps(function)
    def execute(*args, **kwargs):
        def expired(signum, frame):
            raise EvaluationExpired()
        previous = signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, WALL_SEC)
        try:
            return function(*args, **kwargs)
        except EvaluationExpired:
            raise TimeoutError(f"complete evaluation exceeded {WALL_SEC:g} seconds") from None
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
    return execute


def atomic_json(path: Path, value: dict, *, private: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.chmod(0o600 if private else 0o644)
    os.replace(temporary, path)


def summary(result: dict) -> dict:
    score, receipt = result["score"], result["receipt"]
    return {"metric": score["metric"], "validity": score["validity"],
            "complete": True, "execution_ok": True, "failed_cases": 0,
            "failure_mode": score["failure_mode"], "cases": score["executions"],
            "public_cases": 0, "public_input_fingerprint_sha256": "none",
            "input_fingerprint_sha256": receipt["input_fingerprint_sha256"],
            "output_fingerprint_sha256": receipt["output_fingerprint_sha256"],
            "source_sha256": receipt["source_sha256"],
            "source_archive_sha256": receipt["source_archive_sha256"],
            "primary_datasets": score["primary_datasets"],
            "panel_fingerprint_sha256": receipt["panel_fingerprint_sha256"],
            "dependency_mode": receipt["dependency_mode"],
            "workers": receipt["workers"], "resources": receipt["resources"],
            "wall_sec": receipt["complete_evaluation_wall_sec"]}


@bounded
def evaluate_candidate(app_dir=None, python_executable=None, audit_path=None,
                       resources_prepared=False, *, panel=None, phase: str = "final") -> dict:
    started = time.monotonic()
    app_dir = os.path.abspath(app_dir or os.environ.get("APP_DIR", "/app"))
    spec = json.loads((TESTS / "ladder/spec.json").read_text())
    if (spec["time_limit_sec"] != WALL_SEC
        or spec["held_out"]["total_procedure_executions"] != hidden_generator.EXPECTED_EXECUTIONS
        or spec["execution"]["dataset_workers"] != panel_runner.WORKERS
        or spec["execution"]["cpus_per_evaluation"] != panel_runner.WORKERS):
        raise ValueError("evaluation budgets and panel dimensions disagree")
    if not resources_prepared:
        runtime.select_resources(spec)
    if phase not in ("final", "feedback"):
        raise ValueError(f"unsupported panel phase: {phase}")
    expected_version = final_panel.PANEL_VERSION if phase == "final" else final_panel.FEEDBACK_PANEL_VERSION
    if panel is None:
        panel = final_panel.load_release_panel(
            Path(os.environ.get("TASK_PRIVATE_PANEL_PATH", TESTS / "private" / final_panel.PANEL_FILENAME)),
            phase=phase,
        )
    elif not isinstance(panel, final_panel.ReleasePanel) or panel.version != expected_version:
        raise ValueError(f"explicit panel does not match phase {phase!r}")
    python = python_executable or PINNED_PYTHON
    if python != PINNED_PYTHON:
        raise ValueError("all scored procedures use the same pinned scientific runtime")
    audit_target = Path(audit_path).resolve() if audit_path else None
    if audit_target is not None:
        for boundary in (Path(app_dir).resolve(), Path(os.environ.get("LOG_DIR", "/logs")).resolve()):
            if audit_target == boundary or audit_target.is_relative_to(boundary):
                raise ValueError("private audit must be outside application and public logs")
        audit_target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        parent = audit_target.parent.stat()
        if parent.st_uid != os.geteuid() or stat.S_IMODE(parent.st_mode) & 0o077:
            raise PermissionError("private audit requires a grader-owned private directory")
    archive_sha256 = None
    with submission.capture_submission(app_dir, str(TESTS)) as capture:
        if audit_target is not None:
            archive = audit_target.with_suffix(".source.tar.gz")
            temporary = archive.with_suffix(".tmp")
            with tarfile.open(temporary, "w:gz") as bundle:
                for name in sorted(capture["files"]):
                    bundle.add(Path(capture["path"]) / name, arcname=name, recursive=False)
            temporary.chmod(0o600)
            os.replace(temporary, archive)
            archive_sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()
        run = panel_runner.run_panel(capture["path"], panel.root_seed,
                                     WALL_SEC - (time.monotonic() - started), python)
        score = score_suite(run["records"], run["outputs"], run["elapsed_s"])
    receipt = {"panel_version": panel.version,
               "panel_fingerprint_sha256": panel.fingerprint_sha256,
               "input_fingerprint_sha256": hashlib.sha256("".join(row["input_sha256"] for row in run["records"]).encode()).hexdigest(),
               "output_fingerprint_sha256": hashlib.sha256(json.dumps(run["outputs"], sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
               "source_sha256": capture["source_sha256"], "source_files": capture["files"],
               "source_archive_sha256": archive_sha256,
               "source_bytes": capture["source_bytes"], "dependency_mode": "immutable_image_runtime",
               "executions": len(run["records"]), "workers": run["workers"],
               "complete_evaluation_wall_sec": time.monotonic() - started,
               "status": "complete", "failure_mode": score["failure_mode"],
               "resources": runtime.resource_usage()}
    if audit_target is not None:
        atomic_json(audit_target, {"receipt": receipt, "score": score})
    return {"receipt": receipt, "score": score}
