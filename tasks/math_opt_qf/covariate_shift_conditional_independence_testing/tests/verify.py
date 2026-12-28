#!/usr/bin/env python3
"""Fail-closed final verifier comparing candidate against signed precomputed anchors."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import stat
import sys
from collections import Counter
from pathlib import Path


sys.path.insert(0, "/opt/task_infra")
try:
    from metadata import load_metadata
except ModuleNotFoundError:
    from climb_bench.metadata import load_metadata


def _reexec_venv() -> None:
    if os.environ.get("TASK_ORACLE_REEXEC") == "1":
        return
    executable = os.environ.get(
        "TASK_GRADER_PYTHON", "/opt/frontierstats-venv/bin/python"
    )
    if not os.path.exists(executable) or os.path.realpath(
        executable
    ) == os.path.realpath(sys.executable):
        return
    clean = {
        key: value
        for key, value in os.environ.items()
        if key not in ("PYTHONPATH", "PYTHONHOME")
    }
    clean["TASK_ORACLE_REEXEC"] = "1"
    os.execve(executable, [executable, "-I", os.path.abspath(__file__)], clean)


_reexec_venv()
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TESTS_DIR)

import hidden_generator as generator  # noqa: E402
import final_panel  # noqa: E402
import metrics  # noqa: E402
from pipeline import step_1_submission as submission  # noqa: E402
from pipeline import step_2_runner as runner  # noqa: E402
from pipeline import step_3_scorer as scorer  # noqa: E402

_GENERATOR_REVISION_SHA256 = (
    "56f0bc01293d7b476cb78e8c5493c1e926e7a0ac01822c6d0eff158b1720bd51"
)
_FINAL_PANEL_LOADER_SHA256 = (
    "97ae979d0d851fff678814c82d1c87d2237f46eb6937ae7d274e1aa3e4679e47"
)
_VALIDITY_REFERENCE_SHA256 = (
    "bc6c8e17685ff4b9a2800c7ddbad93e29f39984bc1a76a534ced07988a809ccd"
)


def _atomic(path: str, value: dict) -> None:
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
    os.chmod(temp, 0o644)
    os.replace(temp, path)


def _write(log_dir: str, detail: dict) -> None:
    os.makedirs(log_dir, exist_ok=True)
    finite = {
        key: int(value) if isinstance(value, bool) else value
        for key, value in detail.items()
        if isinstance(value, (int, float)) and math.isfinite(float(value))
    }
    _atomic(
        os.path.join(log_dir, "reward.json"),
        {"reward": float(finite.get("reward", 0.0))},
    )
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
            "ladder_progress": 0.0,
            "horizon_index": 0.0,
            "dynamics_infer_wall_sec": 0.0,
        },
    )
    raise SystemExit(0)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    )
    for path in files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        content = path.read_bytes()
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _installed_execution_hashes(root: Path) -> dict[str, str] | None:
    try:
        handout_dir = root / "_handout"
        pipeline_dir = root / "pipeline"
        if not handout_dir.is_dir() or not pipeline_dir.is_dir():
            return None
        if (
            _sha256(root / "metrics.py") != _sha256(handout_dir / "metrics.py")
            or _sha256(root / "contract.py") != _sha256(handout_dir / "contract.py")
        ):
            return None
        values = {
            "generator_revision_sha256": _sha256(root / "hidden_generator.py"),
            "validity_reference_sha256": _sha256(root / "validity_reference.json"),
            "final_panel_loader_sha256": _sha256(root / "final_panel.py"),
            "handout_tree_sha256": _tree_sha256(handout_dir),
            "scoring_tree_sha256": _tree_sha256(pipeline_dir),
            "baseline_source_sha256": _sha256(handout_dir / "candidate.py"),
        }
        for rung in ("L1", "L2", "L3"):
            values[f"{rung.lower()}_source_sha256"] = _sha256(
                root / "_solution" / rung / "candidate.py"
            )
        return values
    except OSError:
        return None


def _validity_sample_sizes() -> dict[str, int]:
    per_family = generator.FINAL_NULL_REPS_PER_STRATUM
    sizes = {"pooled": len(generator.FORMAL_STRATA) * per_family}
    for spec in generator.FORMAL_STRATA:
        groups = (
            f"route:{spec.route}",
            f"shift:{spec.shift}",
            f"variables:{spec.variable_mode}",
            f"z_family:{spec.z_family}",
            f"route_shift:{spec.route}|{spec.shift}",
            f"route_variables:{spec.route}|{spec.variable_mode}",
            f"family:{spec.name}",
        )
        for group in groups:
            sizes[group] = sizes.get(group, 0) + per_family
    return dict(sorted(sizes.items()))


def _trusted_artifact_error(tests_dir: str) -> str:
    root = Path(tests_dir)
    if _sha256(root / "hidden_generator.py") != _GENERATOR_REVISION_SHA256:
        return "grader generator does not match the declared input revision"
    if _sha256(root / "final_panel.py") != _FINAL_PANEL_LOADER_SHA256:
        return "fixed final-panel loader does not match the declared source"
    profile_path = root / "validity_reference.json"
    if _sha256(profile_path) != _VALIDITY_REFERENCE_SHA256:
        return "validity-reference profile does not match the declared source"
    try:
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "validity-reference profile is malformed"
    sample_sizes = _validity_sample_sizes()
    checks = len(sample_sizes) * (len(metrics.P_VALUE_GRID) + 1)
    expected_allowances = {
        f"{group}@@{threshold:.3f}": metrics.closed_form_uniform_allowance(
            sample_size, threshold, checks
        )
        for group, sample_size in sample_sizes.items()
        for threshold in metrics.P_VALUE_GRID
    }
    allowances = profile.get("allowances")
    if (
        profile.get("schema_version") != 2
        or profile.get("contract") != "exact_uniform_binomial_acceptance_cp_envelope"
        or profile.get("generator_revision_sha256") != _GENERATOR_REVISION_SHA256
        or profile.get("familywise_error") != metrics.FAMILYWISE_ERROR
        or profile.get("p_value_grid") != list(metrics.P_VALUE_GRID)
        or profile.get("validity_group_count") != len(sample_sizes)
        or profile.get("simultaneous_checks") != checks
        or profile.get("sample_sizes") != sample_sizes
        or not isinstance(allowances, dict)
        or set(allowances) != set(expected_allowances)
        or any(
            not math.isclose(float(allowances[key]), value, rel_tol=0.0, abs_tol=1e-15)
            for key, value in expected_allowances.items()
        )
    ):
        return "validity-reference profile provenance is inconsistent"
    return ""


def _is_sha256(value: object) -> bool:
    return bool(
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _reference_revisions_match(root: Path, receipt: dict) -> bool:
    current = (_GENERATOR_REVISION_SHA256, _VALIDITY_REFERENCE_SHA256)
    received = (
        receipt.get("generator_revision_sha256"),
        receipt.get("validity_reference_sha256"),
    )
    try:
        actual = (
            _sha256(root / "hidden_generator.py"),
            _sha256(root / "validity_reference.json"),
        )
    except OSError:
        return False
    return actual == current and received == current


def _artifact_path(root: Path, relative: object, max_bytes: int) -> Path | None:
    rel = Path(str(relative or ""))
    if rel.is_absolute() or ".." in rel.parts or rel.parts[:2] != ("ladder", "artifacts"):
        return None
    path = root / rel
    try:
        info = path.lstat()
    except OSError:
        return None
    return path if stat.S_ISREG(info.st_mode) and info.st_size <= max_bytes else None


def _signed_reference_metadata(tests_dir: str) -> bool:
    root = Path(tests_dir).resolve()
    required_evidence = {
        "fixed_calibration",
        "audit_calibration",
        "oracle_e2e",
        "nop_e2e",
        "agent_calibration",
        "l3_independent_review",
    }
    try:
        spec = json.loads((root / "ladder" / "spec.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    test_oracle = spec.get("test_oracle")
    anchors = test_oracle.get("rung_anchors") if isinstance(test_oracle, dict) else None
    image_digest = spec.get("calibration_image_digest_sha256")
    if (
        spec.get("ladder_mode") != "precomputed"
        or not isinstance(anchors, dict)
        or set(anchors) != {"baseline", "L1", "L2", "L3"}
        or any(
            not _is_finite_number(value) or not 0.0 <= float(value) <= 1.0
            for value in anchors.values()
        )
        or not _is_sha256(image_digest)
    ):
        return False
    installed = _installed_execution_hashes(root)
    if installed is None:
        return False
    for rung in ("L1", "L2", "L3"):
        try:
            meta = load_metadata(root / "ladder" / rung.lower() / "meta.yaml")
            source_sha = str(meta["attributes"]["runnable_source_sha256"])
            score = meta["score"]
            receipt_path = _artifact_path(root, meta["attributes"]["signature_file"], 1_000_000)
        except (KeyError, OSError, TypeError, ValueError):
            return False
        score_value = score.get("value")
        if (
            not score.get("eligible")
            or not _is_finite_number(score_value)
            or not _is_sha256(source_sha)
            or source_sha != installed[f"{rung.lower()}_source_sha256"]
            or score.get("source_sha256") != source_sha
            or not _is_sha256(score.get("signature_sha256"))
            or receipt_path is None
            or _sha256(receipt_path) != score["signature_sha256"]
        ):
            return False
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        execution_hashes = receipt.get("execution_hashes")
        fixed_metric = receipt.get("fixed_panel_metric")
        if (
            receipt.get("schema_version") != 1
            or receipt.get("rung") != rung
            or receipt.get("source_sha256") != source_sha
            or receipt.get("panel_fingerprint_sha256") != final_panel.EXPECTED_PANEL_FINGERPRINT_SHA256
            or not _reference_revisions_match(root, receipt)
            or not isinstance(execution_hashes, dict)
            or any(execution_hashes.get(key) != value for key, value in installed.items())
            or receipt.get("image_digest_sha256") != image_digest
            or int(receipt.get("audit_root_count", 0)) != 5
            or not _is_finite_number(fixed_metric)
            or fixed_metric != anchors[rung]
            or not math.isclose(
                float(score_value), float(anchors[rung]),
                rel_tol=0.0, abs_tol=1e-12,
            )
        ):
            return False
        evidence = receipt.get("evidence")
        if not isinstance(evidence, dict) or set(evidence) != required_evidence:
            return False
        evidence_paths: dict[str, Path] = {}
        for name, item in evidence.items():
            if not isinstance(item, dict) or not _is_sha256(item.get("sha256")):
                return False
            evidence_path = _artifact_path(root, item.get("file"), 10_000_000)
            if evidence_path is None or _sha256(evidence_path) != item["sha256"]:
                return False
            evidence_paths[name] = evidence_path
        try:
            fixed_report = json.loads(
                evidence_paths["fixed_calibration"].read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            return False
        fixed_rows = fixed_report.get("rows", []) if isinstance(fixed_report, dict) else []
        if (
            not isinstance(fixed_rows, list)
            or len(fixed_rows) != 1
            or not isinstance(fixed_rows[0], dict)
            or fixed_report.get("image_digest_sha256") != image_digest
            or any(
                not isinstance(fixed_rows[0].get(name), dict)
                or not _is_finite_number(fixed_rows[0][name].get("metric"))
                or fixed_rows[0][name].get("metric") != value
                for name, value in anchors.items()
            )
        ):
            return False
        if rung == "L3":
            review_path = _artifact_path(root, receipt.get("independent_review_file"), 10_000_000)
            if review_path is None or _sha256(review_path) != receipt.get("independent_review_sha256"):
                return False
            try:
                review = json.loads(review_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return False
            review_findings = review.get("findings")
            if (
                review.get("schema_version") != 1
                or review.get("task") != "frontierstats-covariate-shift-cit-extension"
                or review.get("decision") != "approved"
                or review.get("source_sha256") != source_sha
                or not isinstance(review.get("reviewer_provider"), str)
                or not review["reviewer_provider"].strip()
                or not isinstance(review.get("reviewer_model"), str)
                or not review["reviewer_model"].strip()
                or not isinstance(review_findings, list)
                or any(
                    not isinstance(item, dict)
                    or item.get("severity") not in {"minor", "note"}
                    or not isinstance(item.get("text"), str)
                    for item in review_findings
                )
            ):
                return False
    return True


def _segment(value: float, low: float, high: float) -> float:
    if not all(math.isfinite(item) for item in (value, low, high)) or high <= low:
        return 0.0
    return max(0.0, min(1.0, (value - low) / (high - low)))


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
    except Exception:
        return None


def _restore_submission(app_dir: str, tests_dir: str) -> tuple[str, bool]:
    try:
        return submission.restore_fixed_files(app_dir, tests_dir), False
    except Exception as current_error:
        snapshots = _load_snapshot_helper()

        def _runnable(path: str) -> bool:
            try:
                submission.restore_fixed_files(path, tests_dir)
                return True
            except Exception:
                return False

        alternate = snapshots and snapshots.restore_latest(_runnable)
        if not alternate:
            raise current_error
        print(
            "[snapshot] current source is unrunnable; verifying the latest "
            "runnable loop-test snapshot",
            file=sys.stderr,
        )
        return str(alternate), True


def _run(
    app_dir: str, records: list[dict], timeout: float, python_path: str
) -> tuple[float, dict]:
    run = runner.run_suite(app_dir, records, timeout, python_executable=python_path)
    errors = Counter(
        str(output.get("error_type", "UnknownError"))
        for output in run.get("outputs", [])
        if not isinstance(output, dict) or output.get("status") != "ok"
    )
    if run.get("status") != "ok" or errors:
        print(
            f"[runner] status={run.get('status')} outputs="
            f"{len(run.get('outputs', []))}/{len(records)} errors={dict(errors)}",
            file=sys.stderr,
        )
    result = scorer.score_suite(
        records, run.get("outputs", []), run.get("elapsed_s", timeout)
    )
    return float(result["metric"]), {"run": run, "score": result}


def main() -> None:
    tests_dir = os.environ.get("TESTS_DIR", _TESTS_DIR)
    submitted_app_dir = os.path.abspath(os.environ.get("APP_DIR", "/app"))
    log_dir = os.environ.get("LOG_DIR", "/logs/verifier")
    try:
        app_dir, snapshot_fallback = _restore_submission(submitted_app_dir, tests_dir)
        with open(
            os.path.join(tests_dir, "ladder", "spec.json"), encoding="utf-8"
        ) as handle:
            spec = json.load(handle)
        if spec.get("ladder_mode") != "precomputed":
            raise ValueError(f"unsupported ladder mode: {spec.get('ladder_mode')}")
        integrity_error = _trusted_artifact_error(tests_dir)
        if integrity_error:
            raise ValueError(integrity_error)
        panel_path = Path(
            os.environ.get(
                "TASK_PRIVATE_PANEL_PATH",
                f"/opt/task_grader/private/{final_panel.PANEL_FILENAME}",
            )
        )
        panel = final_panel.load_release_panel(panel_path)
        records = generator.final_suite(
            panel.block_seeds(), panel.derive_seed("ordering")
        )
        audit_manifest = final_panel.public_audit_manifest(
            panel, records, _GENERATOR_REVISION_SHA256
        )
        os.makedirs(log_dir, exist_ok=True)
        _atomic(os.path.join(log_dir, "suite_audit_manifest.json"), audit_manifest)
        timeout = float(spec["time_limit_sec"])
        agent_python = os.path.join(submitted_app_dir, ".venv", "bin", "python")
        if not os.path.exists(agent_python):
            raise OSError("candidate interpreter is missing")
        agent_metric, agent_detail = _run(app_dir, records, timeout, agent_python)
        test_oracle = spec.get("test_oracle")
        anchors = test_oracle.get("rung_anchors") if isinstance(test_oracle, dict) else {}
        raw_baseline = anchors.get("baseline") if isinstance(anchors, dict) else None
        baseline = float(raw_baseline) if _is_finite_number(raw_baseline) else 0.0
        refs = {}
        for tag in ("L1", "L2", "L3"):
            raw_ref = (
                load_metadata(Path(tests_dir) / "ladder" / tag.lower() / "meta.yaml")
                .get("score", {})
                .get("value")
            )
            refs[tag] = float(raw_ref) if _is_finite_number(raw_ref) else 0.0
    except Exception as exc:
        _fail(log_dir, f"setup or execution failed: {exc}")

    tie = float(spec["tie_tolerance"])
    monotonic = (
        refs["L1"] - baseline >= tie
        and refs["L2"] - refs["L1"] >= tie
        and refs["L3"] - refs["L2"] >= tie
    )
    refs_signed = _signed_reference_metadata(tests_dir)
    release_blocked = (
        bool(spec.get("release_blocked", True))
        or not bool(spec.get("release_ready", False))
        or not refs_signed
    )
    all_ok = (
        agent_detail["run"].get("status") == "ok"
        and int(agent_detail["score"].get("correctness", 0)) == 1
    )
    refs_available = monotonic and not release_blocked
    if refs_available and all_ok:
        if agent_metric < refs["L1"]:
            progress = _segment(agent_metric, baseline, refs["L1"])
        elif agent_metric < refs["L2"]:
            progress = 1.0 + _segment(agent_metric, refs["L1"], refs["L2"])
        elif agent_metric < refs["L3"]:
            progress = 2.0 + _segment(agent_metric, refs["L2"], refs["L3"])
        else:
            progress = 3.0
        horizon_index = (
            _segment(agent_metric, refs["L3"], float(spec["horizon"]["value"]))
            ** float(spec["horizon"]["gamma"])
            if agent_metric >= refs["L3"]
            else 0.0
        )
        reward = progress + horizon_index
    else:
        progress = horizon_index = reward = 0.0

    score = agent_detail["score"]
    # Final reporting only; scientific reward and horizon are already fixed.
    if os.environ.get("CLIMB_STRICT_CLEAR_FINAL"):
        try:
            sys.path.insert(0, "/run/climb-strict-clear")
            from clear_native import emit_raw_inputs
            emit_raw_inputs(__file__, agent_metric, {"l1": refs["L1"], "l2": refs["L2"], "l3": refs["L3"]},
                            valid=bool(all_ok), eligible={level: bool(refs_available) for level in ("l1", "l2", "l3")})
        except Exception as exc:
            print(f"[strict-clear reporting unavailable] {exc}", file=sys.stderr)

    detail = {
        "reward": round(reward, 6),
        "agent_metric": round(agent_metric, 6),
        "baseline_metric": round(baseline, 6),
        "l1_metric": round(refs["L1"], 6),
        "l2_metric": round(refs["L2"], 6),
        "l3_metric": round(refs["L3"], 6),
        "l1_clear": int(refs_available and agent_metric >= refs["L1"] - tie),
        "l2_clear": int(refs_available and agent_metric >= refs["L2"] - tie),
        "l3_clear": int(refs_available and agent_metric >= refs["L3"] - tie),
        "ladder_progress": round(progress, 6),
        "horizon_index": round(horizon_index, 6),
        "correctness": int(all_ok),
        "refs_available": int(refs_available),
        "refs_monotonic": int(monotonic),
        "refs_signed": int(refs_signed),
        "release_blocked": int(release_blocked),
        "snapshot_fallback": int(snapshot_fallback),
        "suite_manifest_written": 1,
        "evaluated_cases": len(records),
        "validity": float(score.get("validity", 0.0)),
        "utility": float(score.get("utility", 0.0)),
        "power": float(score.get("mean_power", 0.0)),
        "worst_decile_power": float(score.get("worst_decile_power", 0.0)),
        "calibration": float(score.get("calibration", 0.0)),
        "mean_generator_calls": float(score.get("mean_generator_calls", 0.0)),
        "generator_efficiency": float(score.get("generator_efficiency", 0.0)),
        "stress_superuniform_excess": float(
            score.get("stress_superuniform_excess", 0.0)
        ),
        "stress_mean_power": float(score.get("stress_mean_power", 0.0)),
        "worst_validity_bound": float(score.get("worst_validity_bound", 1.0)),
        "certified_superuniform_excess": float(
            score.get("certified_superuniform_excess", 1.0)
        ),
        "regression": int(agent_metric + tie < baseline),
        "dynamics_train_wall_sec": 0.0,
        "dynamics_steps": 0,
        "dynamics_tokens": 0,
        "dynamics_infer_wall_sec": round(
            float(agent_detail["run"].get("elapsed_s", 0.0)), 4
        ),
    }
    _write(log_dir, detail)
    print(json.dumps(detail, sort_keys=True), file=sys.stderr)


if __name__ == "__main__":
    main()
