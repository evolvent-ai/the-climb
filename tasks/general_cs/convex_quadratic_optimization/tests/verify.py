#!/usr/bin/env python3
"""Fail-closed fixed-panel QCQP verifier with a precomputed signed ladder."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import stat
import sys
import time
from pathlib import Path

# Modal initializes these variables from the sandbox CPU allocation. Pin the
# evaluator and its candidate children before importing numerical libraries.
os.environ.update(
    OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1", OPENBLAS_CORETYPE="Haswell",
)

import yaml  # noqa: E402

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TESTS_DIR)
sys.path.insert(0, os.path.join(_TESTS_DIR, "_solution"))

import numpy_policy  # noqa: E402

_NUMPY_RUNTIME = numpy_policy.enforce_numpy_policy()

import fixed_suite  # noqa: E402
import final_panel  # noqa: E402
import reference_bundle  # noqa: E402
import suite_generator  # noqa: E402
from evaluation_budget import bounded_evaluation  # noqa: E402
from pipeline import step_1_submission as submission  # noqa: E402
from pipeline import step_2_runner as runner  # noqa: E402
from pipeline import step_3_scorer as scorer  # noqa: E402

_GENERATOR_REVISION_SHA256 = "9a809c36491753ac3f3ac8faab7525c529028b376fc92860f6abf40c4f8a0e34"
_FINAL_PANEL_LOADER_SHA256 = "339061fd6d7ec35fa56e2e41a919f09578db91a68c04ee9f591c25b83ba4fee8"


sys.path.insert(0, "/opt/task_infra")
try:
    from metadata import load_metadata, validate_metadata, write_metadata
except ModuleNotFoundError:
    from climb_bench.metadata import load_metadata, validate_metadata, write_metadata


def _atomic(path: str, value: dict) -> None:
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
    os.chmod(temp, 0o644)
    os.replace(temp, path)


def _write(log_dir: str, detail: dict) -> None:
    os.makedirs(log_dir, exist_ok=True)
    finite = {
        key: (int(value) if isinstance(value, bool) else value)
        for key, value in detail.items()
        if isinstance(value, (int, float)) and math.isfinite(float(value))
    }
    _atomic(os.path.join(log_dir, "reward.json"), {"reward": finite.get("reward", 0.0)})
    _atomic(os.path.join(log_dir, "reward_detail.json"), finite)


def _fail(log_dir: str, message: str) -> None:
    print(f"FAIL: {message}", file=sys.stderr)
    _write(
        log_dir,
        {
            "reward": 0.0,
            "correctness": 0,
            "refs_available": 0,
            "refs_monotonic": 0,
            "refs_signed": 0,
            "release_blocked": 1,
        },
    )
    raise SystemExit(0)


def _source_gate(artifact_dir: str) -> str:
    for name, limit in (("solver.py", 512_000), ("config.yaml", 200_000)):
        path = os.path.join(artifact_dir, name)
        try:
            info = os.lstat(path)
        except OSError as exc:
            return f"{name} unavailable: {exc}"
        if not stat.S_ISREG(info.st_mode):
            return f"{name} must be a regular file"
        if info.st_size > limit:
            return f"{name} exceeds the {limit}-byte cap"
    try:
        source = Path(artifact_dir, "solver.py").read_text(encoding="utf-8")
        compile(source, "solver.py", "exec")
    except Exception as exc:
        return f"solver.py does not compile: {exc}"
    return ""


def _sha256_concat(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _trusted_artifact_error(tests_dir: str) -> str:
    root = Path(tests_dir)
    generator_hash = _sha256_concat(
        [root / "suite_generator.py", root / "problem_core.py", root / "numpy_policy.py"]
    )
    expected_generator = _GENERATOR_REVISION_SHA256
    if generator_hash != expected_generator:
        return "grader generator bundle does not match the declared input revision"
    if _sha256_concat([root / "final_panel.py"]) != _FINAL_PANEL_LOADER_SHA256:
        return "fixed final-panel loader does not match the declared source"

    for rung in ("L1", "L2", "L3"):
        meta = load_metadata(root / "ladder" / rung.lower() / "meta.yaml")
        expected = str(meta["method"]["provenance"].get("artifact_sha256", ""))
        actual = reference_bundle.bundle_sha256(root / "_solution", rung)
        if not expected or actual != expected:
            return f"{rung} reference bundle does not match provenance"
        if rung == "L3":
            prompt = root / "_solution" / "L3" / "PROMPT.md"
            expected_prompt = str(meta["method"]["provenance"].get("prompt_sha256", ""))
            if not expected_prompt or _sha256_concat([prompt]) != expected_prompt:
                return "L3 prompt does not match provenance"

    return ""


def _is_sha256(value: object) -> bool:
    return bool(
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _is_immutable_image_ref(value: object) -> bool:
    if not isinstance(value, str) or "@sha256:" not in value:
        return False
    repository, digest = value.rsplit("@sha256:", 1)
    return repository.startswith("ghcr.io/") and _is_sha256(digest)


def _signed_references(tests_dir: str, spec: dict) -> tuple[dict[str, float], bool]:
    """Load anchors only when metadata and one source-bound receipt agree."""
    root = Path(tests_dir).resolve()
    anchors = spec.get("test_oracle", {}).get("rung_anchors", {})
    refs = {"baseline": 0.0, "L1": 0.0, "L2": 0.0, "L3": 0.0}
    try:
        baseline = float(anchors["baseline"])
    except (KeyError, TypeError, ValueError):
        return refs, False
    if not math.isfinite(baseline):
        return refs, False
    refs["baseline"] = baseline
    receipt_path: Path | None = None
    receipt_sha: str | None = None
    expected_sources: dict[str, str] = {}
    for rung in ("L1", "L2", "L3"):
        try:
            meta = load_metadata(root / "ladder" / rung.lower() / "meta.yaml")
            score = meta["score"]
            value = float(score["value"])
            expected_source = meta["method"]["provenance"]["artifact_sha256"]
            receipt_relative = Path(meta["attributes"]["signature_file"])
            anchor = float(anchors[rung.lower()])
        except (KeyError, OSError, TypeError, ValueError, yaml.YAMLError):
            return refs, False
        if not meta["score"]["eligible"] or not math.isfinite(value):
            return refs, False
        if not math.isclose(value, anchor, rel_tol=0.0, abs_tol=1e-12):
            return refs, False
        if (
            not _is_sha256(expected_source)
            or score.get("source_sha256") != expected_source
        ):
            return refs, False
        if not _is_sha256(score.get("signature_sha256")):
            return refs, False
        if (
            receipt_relative.is_absolute()
            or ".." in receipt_relative.parts
            or receipt_relative.parts[:2] != ("ladder", "artifacts")
        ):
            return refs, False
        receipt = root / receipt_relative
        try:
            info = receipt.lstat()
        except OSError:
            return refs, False
        if not stat.S_ISREG(info.st_mode) or info.st_size > 1_000_000:
            return refs, False
        if _sha256_concat([receipt]) != score["signature_sha256"]:
            return refs, False
        if receipt_path is not None and receipt != receipt_path:
            return refs, False
        if receipt_sha is not None and score["signature_sha256"] != receipt_sha:
            return refs, False
        receipt_path = receipt
        receipt_sha = score["signature_sha256"]
        expected_sources[rung] = expected_source
        refs[rung] = value
    try:
        signed = json.loads(receipt_path.read_text(encoding="utf-8"))
        signed_scores = signed["scores"]
        signed_sources = signed["sources"]
        receipt_ok = bool(
            signed["schema_version"] == 2
            and signed["metric"] == spec["metric"]
            and signed["numpy_policy"] == spec["numpy_policy"] == numpy_policy.policy_identity()
            and _is_immutable_image_ref(signed["image_digest"])
            and signed["panel_fingerprint_sha256"]
            == spec["held_out"]["release_panel_fingerprint_sha256"]
            and float(signed["time_limit_sec_per_instance"])
            == float(spec["time_limit_sec_per_instance"])
            and set(signed_scores) == set(refs)
            and set(signed_sources) == set(expected_sources)
            and all(
                math.isclose(
                    float(signed_scores[name]), value, rel_tol=0.0, abs_tol=1e-12
                )
                for name, value in refs.items()
            )
            and all(
                signed_sources[name] == value
                for name, value in expected_sources.items()
            )
        )
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return refs, False
    return refs, receipt_ok


def _load_snapshot_helper():
    path = os.path.join(
        os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"), "snapshot_restore.py"
    )
    try:
        spec = importlib.util.spec_from_file_location("task_snapshot_restore", path)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    except OSError:
        return None


def _candidate_python_path() -> str:
    venv = os.environ.get("TASK_PREBUILT_VENV", "/app/.venv")
    for name in ("python", "python3"):
        path = os.path.join(venv, "bin", name)
        if os.path.isfile(path) or os.path.islink(path):
            return path
    raise RuntimeError("candidate venv python is unavailable")


def _segment(value: float, lower: float, upper: float) -> float:
    return (
        max(0.0, min(1.0, (value - lower) / (upper - lower))) if upper > lower else 0.0
    )


def _certificate_ok(detail: dict) -> bool:
    return bool(
        detail["objective_match"] <= 1e-7
        and detail["max_violation"] <= 1e-9
        and detail["box_violation"] <= 1e-12
        and detail["stationarity_inf"] <= 1e-8
        and detail["complementarity_inf"] <= 1e-8
        and detail["bound_complementarity_inf"] <= 1e-10
        and detail["curvature_lb"] >= -1e-14
        and detail["dual_min"] >= -1e-12
        and detail["bound_dual_min"] >= -1e-12
        and detail["stored_stationarity_delta"] <= 1e-10
        and detail["stored_complementarity_delta"] <= 1e-10
        and detail["stored_bound_complementarity_delta"] <= 1e-10
        and detail["stored_curvature_delta"] <= 1e-12
    )


@bounded_evaluation
def evaluate_candidate(phase: str = "final"):
    started = time.monotonic()
    tests_dir = os.environ.get("TESTS_DIR", _TESTS_DIR)
    try:
        app_dir = submission.restore_fixed_files(
            os.environ.get("APP_DIR", "/app"), tests_dir
        )
        gate_error = _source_gate(app_dir)
        if gate_error:
            snapshots = _load_snapshot_helper()
            alternative = snapshots and snapshots.restore_latest(
                lambda path: not _source_gate(path)
            )
            if alternative:
                app_dir = alternative
                submission.restore_fixed_files(app_dir, tests_dir)
                gate_error = _source_gate(app_dir)
                print(
                    "[snapshot] scoring the newest runnable loop-test snapshot",
                    file=sys.stderr,
                )
        if gate_error:
            raise ValueError(gate_error)
        integrity_error = _trusted_artifact_error(tests_dir)
        if integrity_error:
            raise ValueError(integrity_error)
        candidate_python = _candidate_python_path()
        with open(
            os.path.join(tests_dir, "ladder", "spec.json"), encoding="utf-8"
        ) as handle:
            spec = json.load(handle)
        panel = final_panel.load_release_panel(
            Path(tests_dir) / "private" / final_panel.PANEL_FILENAME
        )
    except Exception as exc:
        raise RuntimeError(f"setup failed: {exc}") from exc

    root_seed = final_panel.phase_root_seed(panel, phase)
    try:
        records, manifest = fixed_suite.load(Path(tests_dir), panel, phase)
        runs = {"agent": []}
        details = {"agent": []}
        for index, record in enumerate(records):
            case, reference = scorer.load_scoring_context(
                record["case_path"], record["certificate_path"]
            )
            if suite_generator.realized_coefficients_sha256(case) != record["realized_coefficients_sha256"]:
                raise ValueError(f"{record['profile']} regenerated coefficients differ from the frozen realization")
            certificate = scorer.validate_reference_data(case, reference)
            if not _certificate_ok(certificate):
                raise ValueError(f"{record['profile']} reference certificate failed")
            optimizer_seed = suite_generator.optimizer_seed(root_seed, index)
            run = runner.run_artifact(
                app_dir,
                record["case_path"],
                float(spec["time_limit_sec_per_instance"]),
                seed=optimizer_seed,
                python_executable=candidate_python,
            )
            if run.get("status") not in {"ok", "error", "timeout"}:
                raise RuntimeError("candidate runner returned an unknown status")
            details["agent"].append(
                scorer.score_trajectory_data(
                    case,
                    reference,
                    run,
                    float(spec["time_limit_sec_per_instance"]),
                )
            )
            runs["agent"].append(
                {
                    "status": run.get("status"),
                    "error": run.get("error", ""),
                    "elapsed_s": run.get("elapsed_s", 0.0),
                    "ready_elapsed_s": run.get("ready_elapsed_s", 0.0),
                    "cold_elapsed_s": run.get("cold_elapsed_s", run.get("elapsed_s", 0.0)),
                    "checkpoint_count": len(run.get("checkpoints", ())),
                }
            )
    except Exception as exc:
        raise RuntimeError(f"fixed-panel evaluation failed: {exc}") from exc

    agent_score = scorer.suite_score(records, details["agent"])
    _atomic(
        str(Path(tests_dir) / "private" / "last_evaluation.json"),
        {
            "phase": phase,
            "metric": agent_score,
            "numpy_runtime": _NUMPY_RUNTIME,
            "manifest": manifest,
            "runs": runs["agent"],
            "details": details["agent"],
            "complete_evaluation_wall_sec": time.monotonic() - started,
        },
    )
    return (
        spec,
        agent_score,
        runs,
        details,
        records,
        manifest,
        time.monotonic() - started,
    )


def main() -> None:
    tests_dir = os.environ.get("TESTS_DIR", _TESTS_DIR)
    log_dir = os.environ.get("LOG_DIR", "/logs/verifier")
    try:
        spec, agent_score, runs, details, records, manifest, evaluation_wall_sec = (
            evaluate_candidate()
        )
        os.makedirs(log_dir, exist_ok=True)
        _atomic(os.path.join(log_dir, "suite_audit_manifest.json"), manifest)
    except Exception as exc:
        _fail(log_dir, f"evaluation failed: {type(exc).__name__}: {exc}")
    refs, refs_signed = _signed_references(tests_dir, spec)
    tie = float(spec["tie_tolerance"])
    monotonic = bool(
        refs_signed
        and refs["L1"] - refs["baseline"] >= tie
        and refs["L2"] - refs["L1"] >= tie
        and refs["L3"] - refs["L2"] >= tie
    )
    release_blocked = bool(spec.get("release_blocked", True)) or not refs_signed
    failed_cases = sum(run.get("status") != "ok" for run in runs["agent"])
    agent_ok = failed_cases == 0
    correctness = int(failed_cases < len(runs["agent"]))
    refs_available = monotonic and not release_blocked
    can_score = bool(correctness and refs_available)

    if can_score:
        if agent_score < refs["L1"]:
            progress = _segment(agent_score, refs["baseline"], refs["L1"])
        elif agent_score < refs["L2"]:
            progress = 1.0 + _segment(agent_score, refs["L1"], refs["L2"])
        elif agent_score < refs["L3"]:
            progress = 2.0 + _segment(agent_score, refs["L2"], refs["L3"])
        else:
            progress = 3.0
        horizon_index = (
            _segment(agent_score, refs["L3"], float(spec["horizon"]["value"]))
            ** float(spec["horizon"]["gamma"])
            if agent_score >= refs["L3"]
            else 0.0
        )
        reward = progress + horizon_index
    else:
        progress = horizon_index = reward = 0.0

    agent_errors = [
        float(item.get("best_quality_error", math.inf)) for item in details["agent"]
    ]
    detail = {
        "reward": round(reward, 6),
        "agent_metric": round(agent_score, 6),
        "baseline_metric": round(refs["baseline"], 6),
        "l1_metric": round(refs["L1"], 6),
        "l2_metric": round(refs["L2"], 6),
        "l3_metric": round(refs["L3"], 6),
        "l1_clear": int(can_score and agent_score > refs["L1"] + tie),
        "l2_clear": int(can_score and agent_score > refs["L2"] + tie),
        "l3_clear": int(can_score and agent_score > refs["L3"] + tie),
        "ladder_progress": round(progress, 6),
        "horizon_index": round(horizon_index, 6),
        "correctness": correctness,
        "all_cases_returned_normally": int(agent_ok),
        "failed_cases": failed_cases,
        "refs_available": int(refs_available),
        "refs_monotonic": int(monotonic),
        "refs_signed": int(refs_signed),
        "release_blocked": int(release_blocked),
        "regression": int(agent_score + tie < refs["baseline"]),
        "suite_fingerprint_sha256": manifest["audit_fingerprint_sha256"],
        "suite_manifest_written": 1,
        "complete_evaluation_wall_sec": evaluation_wall_sec,
        "evaluated_instances": len(records),
        "worst_quality_error": max(agent_errors, default=math.inf),
        "dynamics_train_wall_sec": 0.0,
        "dynamics_steps": 0,
        "dynamics_tokens": 0,
        "dynamics_infer_wall_sec": round(
            sum(float(run.get("elapsed_s", 0.0)) for run in runs["agent"]), 4
        ),
    }
    _write(log_dir, detail)
    print(json.dumps(detail, sort_keys=True), file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        _fail(
            os.environ.get("LOG_DIR", "/logs/verifier"),
            f"unexpected verifier error: {exc}",
        )
