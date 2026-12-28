"""Trusted build-and-evaluate composition shared by loop-test and final verifier."""

from __future__ import annotations

from dataclasses import dataclass
import json
import shutil
import tempfile
import time
from pathlib import Path

from pipeline.step_1_build import build_submission
from pipeline.step_2_evaluate import EvaluationMethod, evaluate_suite


@dataclass(frozen=True)
class PreparedMethod:
    execution: EvaluationMethod
    source_tree_sha256: str
    source_archive_sha256: str | None
    binary_sha256: str
    build_seconds: float


def prepare_submission(
    name: str,
    source: Path,
    work: Path,
    progress_path: Path | None,
    *,
    candidate_exec_path: Path = Path("/opt/task_infra/candidate_exec.py"),
    build_inputs_dir: Path = Path("/opt/task-build-inputs"),
    runtime_dir: Path = Path("/opt/task-runtime/artifact"),
    venv_dir: Path = Path("/opt/task-runtime/venv"),
) -> PreparedMethod:
    """Capture source and build it inside the same jail used by loop-test."""
    started = time.monotonic()
    built = build_submission(
        source, work / "cupdlpx_candidate", candidate_exec_path=candidate_exec_path,
        build_inputs_dir=build_inputs_dir, runtime_venv=venv_dir,
        source_archive_path=progress_path.with_suffix(".source.tar.gz") if progress_path else None,
    )
    if progress_path is not None:
        shutil.copyfile(built.binary, progress_path.with_suffix(".binary"))
    return PreparedMethod(
        EvaluationMethod(name, built.binary, runtime_dir, progress_path),
        built.source_tree_sha256, built.source_archive_sha256,
        built.binary_sha256, time.monotonic() - started,
    )


def bind_report(prepared: PreparedMethod, report: dict) -> dict:
    """Bind measured work to its source snapshot and exact clean-built executable."""
    if report["candidate_binary_sha256"] != prepared.binary_sha256:
        raise RuntimeError("evaluation report is not bound to the prepared binary")
    report.update(
        candidate_source_tree_sha256=prepared.source_tree_sha256,
        candidate_source_archive_sha256=prepared.source_archive_sha256,
        build_seconds=prepared.build_seconds,
        full_wall_seconds=report["wall_seconds"] + prepared.build_seconds,
    )
    return report


def build_and_evaluate(
    app_dir: Path,
    tests_dir: Path,
    *,
    phase: str = "loop-test",
    candidate_exec_path: Path = Path("/opt/task_infra/candidate_exec.py"),
    build_inputs_dir: Path = Path("/opt/task-build-inputs"),
    runtime_dir: Path = Path("/opt/task-runtime/artifact"),
    venv_dir: Path = Path("/opt/task-runtime/venv"),
    progress_path: Path | None = None,
) -> dict:
    """Clean-build candidate source and evaluate it on the declared phase suite."""

    started = time.monotonic()
    spec = json.loads((tests_dir / "ladder/spec.json").read_text())
    suite_path = tests_dir / spec[phase]["suite"]
    with tempfile.TemporaryDirectory(prefix="task_cupdlpx_submission_") as temporary:
        prepared = prepare_submission(
            "candidate", app_dir / "source", Path(temporary), progress_path,
            candidate_exec_path=candidate_exec_path,
            build_inputs_dir=build_inputs_dir,
            runtime_dir=runtime_dir,
            venv_dir=venv_dir,
        )
        report = evaluate_suite(
            prepared.execution.binary,
            suite_path,
            candidate_exec_path=candidate_exec_path,
            runtime_dir=runtime_dir,
            venv_dir=venv_dir,
            progress_path=progress_path,
        )
    report["command_wall_seconds"] = time.monotonic() - started
    return bind_report(prepared, report)
