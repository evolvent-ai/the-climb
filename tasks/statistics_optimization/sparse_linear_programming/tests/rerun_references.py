"""Prepare references and measure all methods in serial LP/accuracy blocks."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import time

from ladder_score import score_ladder
from pipeline.step_2_evaluate import EvaluationMethod, SCHEDULE, VERIFIER_WALL_SECONDS, evaluate_methods
from reference_evidence import archive_tree_sha256, bound_file, load_receipt, read_calibration, reference_binding, sha256, validate_report
from run_submission import PreparedMethod, bind_report, prepare_submission


class ReferenceFailure(RuntimeError):
    """A trusted reference failure invalidates the comparison, not the candidate."""


def _write(path: Path, report: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _extract_source(archive_path: Path, app: Path) -> None:
    """Extract a verified archive of bounded regular source files."""
    archive_tree_sha256(archive_path)
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive:
            if member.isdir():
                continue
            path = app / member.name
            path.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                raise ValueError("reference source member is unreadable")
            with source, path.open("xb") as destination:
                shutil.copyfileobj(source, destination)


def prepare_references(
    tests: Path, receipt: dict, work: Path, progress_dir: Path,
    *, hpr_runtime: Path = Path("/opt/hc-reference"),
) -> tuple[PreparedMethod, ...]:
    """Bind the published HPR runtime and clean-build the frozen CUDA methods."""
    if receipt["schema_version"] not in (6, 8) or receipt["ladder_mode"] != "rerun":
        raise ValueError("target-block references require their own calibration")
    prepared = []
    for rung in ("L1", "L2", "L3"):
        started = time.monotonic()
        source = receipt["reference_sources"][rung]
        archive_path = bound_file(tests if receipt["schema_version"] == 8 else tests / "ladder", source)
        if archive_tree_sha256(archive_path) != source["tree_sha256"]:
            raise ValueError("reference source differs from its declared tree")
        progress = progress_dir / (rung + ".progress.json")
        if rung == "L1":
            binary = hpr_runtime / "hpr_candidate"
            snapshot = progress.with_suffix(".source.tar.gz")
            with tarfile.open(archive_path, "r:gz") as expected, tarfile.open(snapshot, "x:gz") as actual:
                for member in expected:
                    if member.isfile():
                        installed = hpr_runtime / "L1" / Path(*Path(member.name).parts[1:])
                        if installed.is_symlink() or not installed.is_file():
                            raise ValueError("installed HPR source is not a regular file")
                        actual.add(installed, arcname=member.name)
            actual_tree = archive_tree_sha256(snapshot)
            if actual_tree != source["tree_sha256"]:
                raise ValueError("installed HPR source differs from the confirmed reference")
            shutil.copyfile(binary, progress.with_suffix(".binary"))
            method = PreparedMethod(
                EvaluationMethod(
                    rung, binary, hpr_runtime, progress,
                    input_magic=bytes.fromhex("4843554c50303100"),
                    output_magic=bytes.fromhex("4843554f55543100"),
                ),
                actual_tree, sha256(snapshot), sha256(binary), time.monotonic() - started,
            )
        else:
            app = work / rung
            app.mkdir()
            _extract_source(archive_path, app)
            method = prepare_submission(rung, app / "source", app, progress)
        if method.source_tree_sha256 != source["tree_sha256"]:
            raise ValueError("reference build changed its registered source")
        prepared.append(method)
    return tuple(prepared)


def evaluate_with_references(app: Path, tests: Path, spec: dict, log_dir: Path) -> tuple[dict, dict[str, float]]:
    """Use one shared suite traversal for candidate and all three live rungs."""
    started = time.monotonic()
    progress_dir = log_dir / "references"
    progress_dir.mkdir(parents=True, exist_ok=False)
    summary = {"complete": False, "started_unix": time.time(),
               "execution": SCHEDULE, "arms": {}}
    summary_path = progress_dir / "rerun.json"
    _write(summary_path, summary)
    try:
        receipt = read_calibration(tests, spec)
        identity = reference_binding(tests, spec, Path("/opt/task-tools"),
                                     Path("/opt/task-build-inputs"), Path("/opt/task_infra"))
        _write(log_dir / "reference_binding.json", {key: identity[key] for key in
               ("historical_protocol_sha256", "current_protocol_sha256")})
    except Exception as error:
        raise ReferenceFailure(str(error)) from error
    suite_path = tests / spec["final"]["suite"]
    if sha256(suite_path) != receipt["suite_sha256"]:
        raise ReferenceFailure("live reference suite differs from the calibrated panel")
    suite = json.loads(suite_path.read_text())
    with tempfile.TemporaryDirectory(prefix="task_paired_evaluation_") as temporary:
        work = Path(temporary)
        candidate_work = work / "candidate"
        candidate_work.mkdir()
        candidate = prepare_submission("candidate", app / "source", candidate_work,
                                       log_dir / "evaluation.progress.json")
        try:
            references = prepare_references(tests, receipt, work, progress_dir)
        except Exception as error:
            raise ReferenceFailure(str(error)) from error
        methods = (candidate, *references)
        try:
            reports = evaluate_methods(
                tuple(method.execution for method in methods), suite_path,
                candidate_exec_path=Path("/opt/task_infra/candidate_exec.py"),
                venv_dir=Path("/opt/task-runtime/venv"), schedule_path=log_dir / "schedule.json",
            )
        except Exception as error:
            raise ReferenceFailure("trusted evaluation did not complete: " + str(error)) from error
        scores = {"baseline": 0.0}
        for method in methods:
            name = method.execution.name
            measured = bind_report(method, reports[name])
            try:
                score = validate_report(measured, suite, reports["candidate"]["records"])
            except Exception as error:
                raise ReferenceFailure("inconsistent evaluation evidence: " + str(error)) from error
            path = log_dir / "evaluation.json" if name == "candidate" else progress_dir / (name + ".json")
            _write(path, measured)
            summary["arms"][name] = {
                "metric": score, "full_wall_seconds": measured["full_wall_seconds"],
                "wall_time_basis": measured["wall_time_basis"],
                "source_tree_sha256": method.source_tree_sha256,
                "binary_sha256": method.binary_sha256,
            }
            if name != "candidate":
                scores[name] = score
            _write(summary_path, summary)
    # Reference preparation only read the declaration. Completion also requires
    # checking every calibration measurement against the actual materialized LPs.
    try:
        load_receipt(tests, spec, reports["candidate"])
        score_ladder(0.0, scores, tolerance=spec["tie_tolerance"],
                     horizon=spec["horizon"]["value"], gamma=spec["horizon"]["gamma"])
    except Exception as error:
        raise ReferenceFailure(str(error)) from error
    command_wall = time.monotonic() - started
    if command_wall >= VERIFIER_WALL_SECONDS:
        raise ValueError("complete serial verifier exceeds its two-hour budget")
    summary.update(complete=True, finished_unix=time.time(), command_wall_seconds=command_wall,
                   full_wall_seconds=command_wall, scores=scores)
    _write(summary_path, summary)
    return reports["candidate"], scores
