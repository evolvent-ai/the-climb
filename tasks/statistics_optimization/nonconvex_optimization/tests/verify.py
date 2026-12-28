#!/usr/bin/env python3
"""Fail-closed fixed-panel verifier with precomputed signed reference anchors."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import stat
import sys
import time
from pathlib import Path

# Modal initializes these variables from the sandbox CPU allocation. Pin the
# evaluator and its candidate children before importing numerical libraries.
os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
    OPENBLAS_CORETYPE="Haswell",
)

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TESTS_DIR)
sys.path.insert(0, os.path.join(_TESTS_DIR, "_solution"))
sys.path.insert(0, os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"))

import numpy_policy  # noqa: E402

_NUMPY_RUNTIME = numpy_policy.enforce_numpy_policy()

import rerun_ladder  # noqa: E402

import fixed_suite  # noqa: E402
import final_panel  # noqa: E402
from landscape_core import instance_wall_sec  # noqa: E402
import holdout  # noqa: E402
import reference_bundle  # noqa: E402
from evaluation_budget import bounded_evaluation  # noqa: E402
from pipeline import step_1_submission as submission  # noqa: E402
from pipeline import step_2_runner as runner  # noqa: E402
from pipeline import step_3_scorer as scorer  # noqa: E402

_GENERATOR_REVISION_SHA256 = (
    "de8d0db3a3cac660693e64fc947d4dd41dd871423ddb32931d2b4cce5ce94f11"
)
_FINAL_PANEL_LOADER_SHA256 = (
    "3819e45df2d8bd7617b2cd48c61893929bbf85c254fcca3ebe96c1c8f4720792"
)


sys.path.insert(0, "/opt/task_infra")
try:
    from metadata import load_metadata, validate_metadata
except ModuleNotFoundError:
    from climb_bench.metadata import load_metadata, validate_metadata


def _atomic_json(path: str, value: dict) -> None:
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
    _atomic_json(
        os.path.join(log_dir, "reward.json"), {"reward": finite.get("reward", 0.0)}
    )
    _atomic_json(os.path.join(log_dir, "reward_detail.json"), finite)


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
    for name, limit in (("optimizer.py", 256_000), ("config.yaml", 200_000)):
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
        source = Path(artifact_dir, "optimizer.py").read_text(encoding="utf-8")
        compile(source, "optimizer.py", "exec")
    except Exception as exc:
        return f"optimizer.py does not compile: {exc}"
    return ""


def _sha256_concat(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _trusted_artifact_error(tests_dir: str) -> str:
    root = Path(tests_dir)
    generator_hash = _sha256_concat(
        [root / "holdout.py", root / "landscape_core.py", root / "numpy_policy.py"]
    )
    expected_generator = _GENERATOR_REVISION_SHA256
    if generator_hash != expected_generator:
        return "grader generator bundle does not match the declared input revision"
    if _sha256_concat([root / "final_panel.py"]) != _FINAL_PANEL_LOADER_SHA256:
        return "fixed final-panel loader does not match the declared source"

    for rung in ("L1", "L2", "L3"):
        meta = load_metadata(root / "ladder" / rung.lower() / "meta.yaml")
        expected = str(meta["method"]["provenance"].get("artifact_sha256", ""))
        try:
            reference_bundle.validate_provenance(root / "_solution", rung, expected)
        except (OSError, ValueError):
            return f"{rung} reference artifact does not match provenance"
        if rung == "L3":
            prompt = root / "_solution" / "L3" / "PROMPT.md"
            expected_prompt = str(meta["method"]["provenance"].get("prompt_sha256", ""))
            if not expected_prompt or _sha256_concat([prompt]) != expected_prompt:
                return "L3 prompt does not match provenance"

    return ""


def _reference_sources(tests_dir):
    root = Path(tests_dir)
    return {
        "baseline": _sha256_concat(
            [root / "_handout" / "optimizer.py", root / "_handout" / "config.yaml"]
        ),
        **{
            rung: reference_bundle.bundle_sha256(root / "_solution", rung)
            for rung in ("L1", "L2", "L3")
        },
    }


def _signed_references(tests_dir: str, spec: dict) -> tuple[dict[str, float], bool]:
    zero = {"baseline": 0.0, "L1": 0.0, "L2": 0.0, "L3": 0.0}
    try:
        root = Path(tests_dir)
        if spec.get("ladder_mode") != "precomputed" or spec.get("release_blocked", True):
            raise ValueError("precomputed ladder has not been formally signed")
        config = spec["rerun"]
        receipt_rel = rerun_ladder.release_receipt_path(spec)
        receipt_path = rerun_ladder._evidence_file(root, receipt_rel)
        digest = rerun_ladder.sha256(receipt_path)
        if digest != config.get("signature_sha256"):
            raise ValueError("release receipt signature mismatch")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        sources = _reference_sources(tests_dir)
        if (
            receipt.get("ladder_mode") != "precomputed"
            or receipt.get("score_authority") != "precomputed"
            or config.get("score_authority") != "precomputed"
            or receipt.get("metric") != spec["metric"]
            or receipt.get("sources") != sources
            or receipt.get("runtime_inputs") != rerun_ladder.runtime_input_binding(root)
            or receipt.get("protocol_sha256") != rerun_ladder._release_protocol_sha256(root, spec)
            or not re.fullmatch(
                r"ghcr\.io/[^@]+@sha256:[0-9a-f]{64}",
                str(receipt.get("calibration_image", "")),
            )
        ):
            raise ValueError("precomputed receipt source/protocol binding mismatch")
        evidence = receipt.get("evidence")
        if not isinstance(evidence, dict) or "formal" not in evidence:
            raise ValueError("formal calibration evidence is missing")
        for item in evidence.values():
            if (
                not isinstance(item, dict)
                or rerun_ladder.sha256(rerun_ladder._evidence_file(root, item["file"]))
                != item.get("sha256")
            ):
                raise ValueError("formal calibration evidence signature mismatch")
        scores = receipt["audit_scores"]
        if set(scores) != set(zero) or not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in scores.values()
        ):
            raise ValueError("invalid precomputed anchor scores")
        baseline_evidence = evidence.get("baseline") or evidence["formal"]
        if spec.get("baseline") != {
            "authority": "signed_release",
            "measurement_sha256": baseline_evidence["sha256"],
            "signature_file": receipt_rel,
            "signature_sha256": digest,
            "source": "release_calibration",
            "source_sha256": sources["baseline"],
            "value": float(scores["baseline"]),
        }:
            raise ValueError("declared baseline does not match signed precomputed receipt")
        for rung in ("L1", "L2", "L3"):
            meta = load_metadata(root / "ladder" / rung.lower() / "meta.yaml")
            validate_metadata(meta, rung=rung, mode="precomputed")
            score, attributes = meta["score"], meta["attributes"]
            if (
                not score["eligible"]
                or attributes.get("authority") != "precomputed"
                or attributes.get("signature_file") != receipt_rel
                or score["signature_sha256"] != digest
                or score["source_sha256"] != sources[rung]
                or score["value"] != scores[rung]
            ):
                raise ValueError(f"{rung} signed metadata mismatch")
        return {key: float(value) for key, value in scores.items()}, True
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(f"Ladder signing unavailable: {exc}", file=sys.stderr)
        return zero, False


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


def _candidate_python() -> str:
    venv = os.environ.get("TASK_PREBUILT_VENV", "/app/.venv")
    for name in ("python", "python3"):
        path = os.path.join(venv, "bin", name)
        if os.path.isfile(path) or os.path.islink(path):
            return path
    raise FileNotFoundError("live candidate venv python is unavailable")


def _run_suite(
    artifact: str,
    instances: list[dict],
    optimizer_seeds: list[int],
    spec: dict,
    python_path: str,
) -> tuple[float, list[dict], list[float]]:
    if len(instances) != len(optimizer_seeds):
        raise ValueError("optimizer seed count does not match suite")
    scores = []
    runs = []
    for instance, optimizer_seed in zip(instances, optimizer_seeds, strict=True):
        result = runner.run_artifact(
            artifact,
            instance,
            min(
                float(spec["time_limit_sec_per_instance"]), instance_wall_sec(instance)
            ),
            optimizer_seed=optimizer_seed,
            python_executable=python_path,
        )
        scores.append(scorer.score_run(instance, result))
        runs.append(result)
    return scorer.suite_score(instances, scores), runs, scores


def _segment(value: float, lower: float, upper: float) -> float:
    if upper <= lower:
        return 0.0
    return max(0.0, min(1.0, (value - lower) / (upper - lower)))


@bounded_evaluation
def evaluate_candidate(
    app_dir=None,
    python_executable=None,
    audit_path=None,
    phase="final",
):
    started = time.monotonic()
    tests_dir = os.environ.get("TESTS_DIR", _TESTS_DIR)
    try:
        app_dir = submission.restore_fixed_files(
            app_dir or os.environ.get("APP_DIR", "/app"), tests_dir
        )
        gate_error = _source_gate(app_dir)
        if gate_error and python_executable is None:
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
        candidate_python = python_executable or _candidate_python()
        with open(
            os.path.join(tests_dir, "ladder", "spec.json"), encoding="utf-8"
        ) as handle:
            spec = json.load(handle)
        rerun_ladder.select_resources(spec, 0, parallel=False)
        panel = final_panel.load_release_panel(
            Path(tests_dir) / "private" / final_panel.PANEL_FILENAME
        )
        root_seed = final_panel.phase_root_seed(panel, phase)
    except Exception as exc:
        raise RuntimeError(f"setup failed: {exc}") from exc

    instances, manifest = fixed_suite.load(Path(tests_dir), panel, phase=phase)
    optimizer_seeds = holdout.optimizer_seeds(root_seed, len(instances))
    agent_score, agent_runs, _ = _run_suite(
        app_dir, instances, optimizer_seeds, spec, candidate_python
    )
    if len(agent_runs) != len(instances) or not instances:
        raise RuntimeError("evaluation did not process every expected case")
    failed_cases = sum(
        run.get("status") != "ok" or int(run.get("calls", 0)) <= 0
        for run in agent_runs
    )
    _atomic_json(
        audit_path or str(Path(tests_dir) / "private" / "last_evaluation.json"),
        {
            "phase": phase,
            "metric": agent_score,
            "manifest": manifest,
            "numpy_runtime": _NUMPY_RUNTIME,
            "runs": agent_runs,
            "failed_cases": failed_cases,
            "complete_evaluation_wall_sec": time.monotonic() - started,
        },
    )
    return (
        spec,
        agent_score,
        agent_runs,
        instances,
        manifest,
        time.monotonic() - started,
    )


def main() -> None:
    tests_dir = os.environ.get("TESTS_DIR", _TESTS_DIR)
    log_dir = os.environ.get("LOG_DIR", "/logs/verifier")
    try:
        result = evaluate_candidate(phase="final")
        spec, agent_score, agent_runs, instances, manifest, evaluation_wall_sec = result
        os.makedirs(log_dir, exist_ok=True)
        _atomic_json(os.path.join(log_dir, "suite_audit_manifest.json"), manifest)
        _atomic_json(os.path.join(log_dir, "numpy_runtime.json"), _NUMPY_RUNTIME)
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
    release_blocked = bool(spec.get("release_blocked", False)) or not refs_signed
    suite_complete = bool(instances) and len(agent_runs) == len(instances)
    successful_cases = sum(
        run.get("status") == "ok" and int(run.get("calls", 0)) > 0 for run in agent_runs
    )
    refs_available = monotonic and not release_blocked

    if refs_available and suite_complete:
        if agent_score < refs["L1"]:
            progress = _segment(agent_score, refs["baseline"], refs["L1"])
        elif agent_score < refs["L2"]:
            progress = 1.0 + _segment(agent_score, refs["L1"], refs["L2"])
        elif agent_score < refs["L3"]:
            progress = 2.0 + _segment(agent_score, refs["L2"], refs["L3"])
        else:
            progress = 3.0
        horizon = float(spec["horizon"]["value"])
        gamma = float(spec["horizon"]["gamma"])
        horizon_index = (
            _segment(agent_score, refs["L3"], horizon) ** gamma
            if agent_score >= refs["L3"]
            else 0.0
        )
        reward = progress + horizon_index
    else:
        progress = horizon_index = reward = 0.0

    detail = {
        "reward": round(reward, 6),
        "agent_metric": round(agent_score, 6),
        "baseline_metric": round(refs["baseline"], 6) if refs_signed else None,
        "l1_metric": round(refs["L1"], 6),
        "l2_metric": round(refs["L2"], 6),
        "l3_metric": round(refs["L3"], 6),
        "l1_clear": int(refs_available and agent_score >= refs["L1"] - tie),
        "l2_clear": int(refs_available and agent_score >= refs["L2"] - tie),
        "l3_clear": int(refs_available and agent_score >= refs["L3"] - tie),
        "ladder_progress": round(progress, 6),
        "horizon_index": round(horizon_index, 6),
        "correctness": int(suite_complete),
        "all_cases_ok": int(successful_cases == len(instances)),
        "successful_cases": successful_cases,
        "failed_cases": len(instances) - successful_cases,
        "refs_available": int(refs_available),
        "refs_monotonic": int(monotonic),
        "refs_signed": int(refs_signed),
        "release_blocked": int(release_blocked),
        "regression": int(refs_signed and agent_score + tie < refs["baseline"]),
        "suite_fingerprint_sha256": manifest["audit_fingerprint_sha256"],
        "suite_manifest_written": 1,
        "complete_evaluation_wall_sec": evaluation_wall_sec,
        "complete_verifier_wall_sec": evaluation_wall_sec,
        "ladder_rerun": 0,
        "evaluated_instances": len(instances),
        "dynamics_train_wall_sec": 0.0,
        "dynamics_steps": 0,
        "dynamics_tokens": 0,
        "dynamics_infer_wall_sec": round(
            sum(float(run["elapsed_s"]) for run in agent_runs), 4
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
