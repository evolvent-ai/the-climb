#!/usr/bin/env python3
"""Evaluate the submitted source and compare with bound reference anchors."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import stat
import sys
import tempfile
from pathlib import Path

import yaml


sys.path.insert(0, "/opt/task_infra")
try:
    from metadata import load_metadata, validate_metadata, write_metadata
except ModuleNotFoundError:
    from climb_bench.metadata import load_metadata, validate_metadata, write_metadata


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

import final_panel  # noqa: E402
from pipeline import step_1_submission as submission  # noqa: E402
from evaluator import evaluate_candidate  # noqa: E402
from evaluation_contract import validate_contract, protocol_binding
from reference_artifacts import install_reference  # noqa: E402


def _atomic(path: str, value: dict) -> None:
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
    os.chmod(temp, 0o644)
    os.replace(temp, path)


def _write(log_dir: str, detail: dict) -> None:
    os.makedirs(log_dir, exist_ok=True)
    payload: dict[str, object] = {}
    for key, value in detail.items():
        if isinstance(value, bool):
            payload[key] = value
        elif isinstance(value, (int, float)) and math.isfinite(float(value)):
            payload[key] = value
        elif isinstance(value, str) or value is None:
            payload[key] = value
    _atomic(
        os.path.join(log_dir, "reward.json"),
        {"reward": float(payload.get("reward", 0.0))},
    )
    _atomic(os.path.join(log_dir, "reward_detail.json"), payload)


def _fail(log_dir: str, message: str, *, submission_error: bool = False) -> None:
    print(f"FAIL: {message}", file=sys.stderr)
    _write(
        log_dir,
        {
            "reward": 0.0,
            "evaluation_completed": submission_error,
            "infra_error": None if submission_error else message[:2000],
            "submission_error": message[:2000] if submission_error else None,
            "correctness": 0,
            "refs_available": 0,
            "refs_monotonic": 0,
            "refs_signed": 0,
            "release_blocked": 0 if submission_error else 1,
            "ladder_progress": 0.0,
            "horizon_index": 0.0,
            "dynamics_infer_wall_sec": 0.0,
        },
    )
    raise SystemExit(0)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _trusted_artifact_error(tests_dir: str) -> str:
    try:
        validate_contract(Path(tests_dir))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return str(exc)
    return ""


def _is_sha256(value: object) -> bool:
    return bool(
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _reference_binding(root: Path, spec: dict) -> dict:
    current = protocol_binding(root, spec)
    historical = {key: value for key, value in current.items() if key != "sha256"}
    declaration = spec.get("historical_installation_binding")
    if declaration is not None:
        if declaration.get("file") != "ladder/current_installation_binding.json":
            raise ValueError("unsupported historical installation binding")
        path = root / declaration["file"]
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 65536:
            raise ValueError("installation binding must be a bounded regular file")
        if _sha256(path) != declaration.get("sha256"):
            raise ValueError("installation binding digest mismatch")
        binding = json.loads(path.read_text())
        if binding.get("schema_version") != 1 or binding.get("current_protocol") != historical:
            raise ValueError("current implementation differs from its installation binding")
        if binding.get("current_spec") != {
            key: value for key, value in spec.items() if key != "historical_installation_binding"
        }:
            raise ValueError("current ladder contract differs from its installation binding")
        historical = binding["historical_protocol"]
        if ({key: value for key, value in historical.items() if key != "files"}
                != {key: value for key, value in current.items() if key not in {"files", "sha256"}}):
            raise ValueError("historical scientific contract differs")
        infra = Path(os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"))
        installed = {
            "infra/candidate_exec.py": _sha256(infra / "candidate_exec.py"),
            "private/release_panel_v10.json": _sha256(root / "private/release_panel_v10.json"),
        }
        if binding.get("installed_files") != installed:
            raise ValueError("selected executor or private panel differs")
    encoded = json.dumps(historical, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {
        "historical_protocol_sha256": hashlib.sha256(encoded).hexdigest(),
        "current_protocol_sha256": current["sha256"],
        "reference_files": historical["files"],
    }


def _signed_reference_metadata(tests_dir: str, ladder_mode: str) -> bool:
    root = Path(tests_dir).resolve()
    required_evidence = {
        "fixed_calibration",
        "audit_calibration",
        "oracle_e2e",
        "nop_e2e",
        "agent_calibration",
        "l3_independent_review",
    }
    spec = json.loads((root / "ladder/spec.json").read_text())
    try:
        identity = _reference_binding(root, spec)
    except (OSError, KeyError, TypeError, ValueError):
        return False
    binding = identity["historical_protocol_sha256"]
    anchors = spec.get("test_oracle", {}).get("rung_anchors", {})
    if (
        set(anchors) != {"baseline", "L1", "L2", "L3"}
        or any(
            not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
            for value in anchors.values()
        )
        or not _is_sha256(spec.get("calibration_image_digest_sha256"))
    ):
        return False
    for rung in ("L1", "L2", "L3"):
        try:
            meta = load_metadata(root / "ladder" / rung.lower() / "meta.yaml")
            source_sha = str(meta["attributes"]["runnable_source_sha256"])
            score = meta["score"]
            receipt_relative = Path(meta["attributes"]["signature_file"])
        except (KeyError, OSError, TypeError, ValueError):
            return False
        score_value = score.get("value")
        if not meta["score"]["eligible"]:
            return False
        if ladder_mode == "precomputed":
            if not isinstance(score_value, (int, float)) or not math.isfinite(
                float(score_value)
            ):
                return False
        elif score_value is not None:
            return False
        if not _is_sha256(source_sha) or score.get("source_sha256") != source_sha:
            return False
        if not _is_sha256(score.get("signature_sha256")):
            return False
        if (
            receipt_relative.is_absolute()
            or ".." in receipt_relative.parts
            or receipt_relative.parts[:2] != ("ladder", "artifacts")
        ):
            return False
        receipt_path = root / receipt_relative
        try:
            info = receipt_path.lstat()
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if not stat.S_ISREG(info.st_mode) or info.st_size > 1_000_000:
            return False
        if _sha256(receipt_path) != score["signature_sha256"]:
            return False
        if (
            receipt.get("execution_hashes", {}).get("protocol_sha256") != binding
            or receipt.get("schema_version") != 1
            or receipt.get("rung") != rung
            or receipt.get("source_sha256") != source_sha
            or receipt.get("source_bundle_sha256") != meta["attributes"].get("source_bundle_sha256")
            or not _is_sha256(receipt.get("source_bundle_sha256"))
            or receipt.get("panel_fingerprint_sha256")
            != final_panel.EXPECTED_PANEL_FINGERPRINT_SHA256
            or receipt.get("generator_revision_sha256")
            != identity["reference_files"]["hidden_generator.py"]
            or receipt.get("validity_reference_sha256")
            != identity["reference_files"]["validity_reference.json"]
            or not _is_sha256(receipt.get("image_digest_sha256"))
            or receipt.get("image_digest_sha256")
            != spec["calibration_image_digest_sha256"]
            or int(receipt.get("audit_root_count", 0)) != 5
        ):
            return False
        if ladder_mode == "precomputed" and not math.isclose(
            float(score_value),
            float(receipt.get("fixed_panel_metric", float("nan"))),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            return False
        if receipt.get("fixed_panel_metric") != anchors[rung]:
            return False
        evidence = receipt.get("evidence")
        if not isinstance(evidence, dict) or set(evidence) != required_evidence:
            return False
        for item in evidence.values():
            if not isinstance(item, dict) or not _is_sha256(item.get("sha256")):
                return False
            evidence_relative = Path(str(item.get("file", "")))
            if (
                evidence_relative.is_absolute()
                or ".." in evidence_relative.parts
                or evidence_relative.parts[:2] != ("ladder", "artifacts")
            ):
                return False
            evidence_path = root / evidence_relative
            try:
                evidence_info = evidence_path.lstat()
            except OSError:
                return False
            if (
                not stat.S_ISREG(evidence_info.st_mode)
                or evidence_info.st_size > 10_000_000
                or _sha256(evidence_path) != item["sha256"]
            ):
                return False
        fixed_report = json.loads(
            (root / evidence["fixed_calibration"]["file"]).read_text()
        )
        fixed_rows = fixed_report.get("rows", [])
        if (
            len(fixed_rows) != 1
            or fixed_report.get("complete") is not True
            or fixed_report.get("protocol_sha256") != binding
            or fixed_report.get("image_digest_sha256")
            != spec["calibration_image_digest_sha256"]
            or any(
                fixed_rows[0].get(name, {}).get("metric") != value
                for name, value in anchors.items()
            )
            or fixed_rows[0].get(rung, {}).get("source_sha256")
            != receipt["source_bundle_sha256"]
            or fixed_rows[0].get(rung, {}).get("source_files")
            != receipt.get("source_files")
        ):
            return False
        if rung == "L3":
            review_relative = Path(str(receipt.get("independent_review_file", "")))
            if (
                review_relative.is_absolute()
                or ".." in review_relative.parts
                or review_relative.parts[:2] != ("ladder", "artifacts")
            ):
                return False
            review_path = root / review_relative
            try:
                review = json.loads(review_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return False
            review_findings = review.get("findings")
            if (
                _sha256(review_path) != receipt.get("independent_review_sha256")
                or review.get("schema_version") != 1
                or review.get("task") != "frontierstats-shift-robust-cit"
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


def _reference_app(tests_dir: str, candidate_path: Path) -> tempfile.TemporaryDirectory:
    temp = tempfile.TemporaryDirectory(prefix="frontierstats_cit_ref_")
    os.chmod(temp.name, 0o755)
    method = (
        "baseline"
        if candidate_path.parent.name == "_handout"
        else candidate_path.parent.name
    )
    install_reference(Path(tests_dir), method, Path(temp.name))
    return temp


def main() -> None:
    tests_dir = os.environ.get("TESTS_DIR", _TESTS_DIR)
    submitted_app_dir = os.path.abspath(os.environ.get("APP_DIR", "/app"))
    log_dir = os.environ.get("LOG_DIR", "/logs/verifier")
    try:
        with open(
            os.path.join(tests_dir, "ladder", "spec.json"), encoding="utf-8"
        ) as handle:
            spec = json.load(handle)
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
        agent_python = os.path.join(submitted_app_dir, ".venv", "bin", "python")
        reference_venv = os.environ.get("TASK_REFERENCE_VENV", "/opt/frontierstats-venv")
        reference_python = os.path.join(reference_venv, "bin", "python")
        if not os.path.exists(agent_python) or not os.path.exists(reference_python):
            raise OSError("candidate or reference interpreter is missing")
    except Exception as exc:
        _fail(log_dir, f"setup or execution failed: {exc}")

    try:
        app_dir, snapshot_fallback = _restore_submission(submitted_app_dir, tests_dir)
    except Exception as exc:
        if str(exc).startswith("trusted handout missing"):
            _fail(log_dir, f"setup or execution failed: {exc}")
        _fail(log_dir, f"submission invalid: {exc}", submission_error=True)

    try:
        agent_detail = evaluate_candidate(
            app_dir,
            agent_python,
            panel=panel,
            receipt_path=Path(tests_dir) / "private/final-evaluation.json",
            phase="final",
        )
        agent_metric = float(agent_detail["score"]["metric"])
        os.makedirs(log_dir, exist_ok=True)
        _atomic(
            os.path.join(log_dir, "suite_audit_manifest.json"), agent_detail["manifest"]
        )

        ladder_mode = str(spec.get("ladder_mode", ""))
        if ladder_mode == "precomputed":
            baseline = float(spec["test_oracle"]["rung_anchors"]["baseline"] or 0.0)
            refs = {}
            for tag in ("L1", "L2", "L3"):
                meta = load_metadata(Path(tests_dir) / "ladder" / tag.lower() / "meta.yaml")
                value = meta.get("score", {}).get("value")
                refs[tag] = (
                    float(value)
                    if isinstance(value, (int, float)) and math.isfinite(float(value))
                    else 0.0
                )
        elif ladder_mode == "rerun":
            baseline_app = _reference_app(
                tests_dir, Path(tests_dir) / "_handout/candidate.py"
            )
            try:
                baseline = float(
                    evaluate_candidate(
                        baseline_app.name, reference_python, panel=panel, phase="final"
                    )["score"]["metric"]
                )
            finally:
                baseline_app.cleanup()
            refs = {}
            for tag in ("L1", "L2", "L3"):
                ref_app = _reference_app(
                    tests_dir, Path(tests_dir) / "_solution" / tag / "candidate.py"
                )
                try:
                    refs[tag] = float(
                        evaluate_candidate(
                            ref_app.name, reference_python, panel=panel, phase="final"
                        )["score"]["metric"]
                    )
                finally:
                    ref_app.cleanup()
        else:
            raise ValueError("unsupported ladder mode")
    except Exception as exc:
        _fail(log_dir, f"setup or execution failed: {exc}")

    tie = float(spec["tie_tolerance"])
    monotonic = (
        refs["L1"] - baseline >= tie
        and refs["L2"] - refs["L1"] >= tie
        and refs["L3"] - refs["L2"] >= tie
    )
    refs_signed = _signed_reference_metadata(tests_dir, ladder_mode)
    if refs_signed:
        identity = _reference_binding(Path(tests_dir), spec)
        _atomic(os.path.join(log_dir, "reference_binding.json"), {
            name: identity[name] for name in ("historical_protocol_sha256", "current_protocol_sha256")
        })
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

    ref_error = (
        None
        if refs_available
        else "reference scoring unavailable: "
        + (
            "unsigned reference metadata"
            if not refs_signed
            else "release blocked"
            if release_blocked
            else "non-monotonic references"
        )
    )
    score = agent_detail["score"]
    detail = {
        "reward": round(reward, 6),
        "evaluation_completed": refs_available,
        "infra_error": ref_error,
        "submission_error": None,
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
        "evaluated_cases": agent_detail["run"]["output_count"],
        "validity": float(score.get("validity", 0.0)),
        "utility": float(score.get("utility", 0.0)),
        "power": float(score.get("mean_power", 0.0)),
        "worst_decile_power": float(score.get("worst_decile_power", 0.0)),
        "mean_generator_calls": float(score.get("mean_generator_calls", 0.0)),
        "stress_superuniform_excess": float(
            score.get("stress_superuniform_excess", 0.0)
        ),
        "stress_mean_power": float(score.get("stress_mean_power", 0.0)),
        "worst_validity_margin": float(score.get("worst_validity_margin", 1.0)),
        "superuniform_excess": float(score.get("superuniform_excess", 1.0)),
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
