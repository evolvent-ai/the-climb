#!/usr/bin/env python3
"""Validate release evidence, emit rung receipts, and open the runtime gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edited_cit_v2 as edited  # noqa: E402

EDITED_RULE_SHA256 = "8c6a7c0ab205eadd2bab8dce06b74214aa77ded64251cc8fbf27efaa0da33102"

TASK = Path(__file__).resolve().parents[1]
TESTS = TASK / "tests"
sys.path.insert(0, str(TESTS))

import final_panel  # noqa: E402
from evaluation_contract import protocol_binding  # noqa: E402
from reference_artifacts import reference_manifest  # noqa: E402

SHA256 = re.compile(r"[0-9a-f]{64}")
RUNGS = ("L1", "L2", "L3")
METHODS = ("baseline", *RUNGS)
TIE_TOLERANCE = 0.01
EVIDENCE_FILES = {
    "fixed_calibration": "release_fixed_v1.json",
    "audit_calibration": "release_audit_v1.json",
    "oracle_e2e": "oracle_e2e_v1.json",
    "nop_e2e": "nop_e2e_v1.json",
    "agent_calibration": "agent_calibration_v1.json",
    "l3_independent_review": "l3_independent_review.json",
}


sys.path.insert(0, "/opt/task_infra")
try:
    from metadata import load_metadata, validate_metadata, write_metadata
except ModuleNotFoundError:
    from climb_bench.metadata import load_metadata, validate_metadata, write_metadata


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


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain one JSON object")
    return value


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() == destination.resolve():
        return
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with source.open("rb") as source_handle, temporary.open("wb") as target_handle:
        shutil.copyfileobj(source_handle, target_handle)
    os.replace(temporary, destination)


def _current_hashes() -> dict[str, str]:
    values = {
        "generator_revision_sha256": _sha256(TESTS / "hidden_generator.py"),
        "validity_reference_sha256": _sha256(TESTS / "validity_reference.json"),
        "handout_tree_sha256": _tree_sha256(TESTS / "_handout"),
        "scoring_tree_sha256": _tree_sha256(TESTS / "pipeline"),
        "final_panel_loader_sha256": _sha256(TESTS / "final_panel.py"),
        "protocol_sha256": protocol_binding(
            TESTS, _read_json(TESTS / "ladder/spec.json")
        )["sha256"],
        "calibration_runner_sha256": _sha256(TASK / "solution" / "run_calibration.py"),
        "baseline_source_sha256": _sha256(TESTS / "_handout" / "candidate.py"),
    }
    for rung in RUNGS:
        values[f"{rung.lower()}_source_sha256"] = _sha256(
            TESTS / "_solution" / rung / "candidate.py"
        )
    values.update(
        {
            f"{name.lower()}_bundle_sha256": reference_manifest(TESTS, name)[
                "source_sha256"
            ]
            for name in METHODS
        }
    )
    return values


def _validate_report(report: dict, expected_rows: int, image_digest: str) -> list[dict]:
    if (
        report.get("schema_version") != 1
        or report.get("task") != "frontierstats-shift-robust-cit"
        or report.get("execution_protocol") != "production_jailed_reference_calibration"
        or report.get("scoring_mode") != "strict_reference"
        or report.get("complete") is not True
    ):
        raise ValueError("unsupported calibration report")
    if report.get("image_digest_sha256") != image_digest:
        raise ValueError("calibration report image binding is wrong")
    for key, expected in _current_hashes().items():
        if report.get(key) != expected:
            raise ValueError(f"calibration report has stale {key}")
    rows = report.get("rows")
    if not isinstance(rows, list) or len(rows) != expected_rows:
        raise ValueError("calibration report row count is wrong")
    for row in rows:
        metrics = []
        input_hashes = set()
        for method in METHODS:
            result = row.get(method)
            if not isinstance(result, dict):
                raise ValueError(f"calibration row is missing {method}")
            if (
                result.get("run_ok") != 1
                or result.get("correctness") != 1.0
                or result.get("output_count") != final_panel.EXPECTED_CASES
            ):
                raise ValueError(f"{method} did not complete its suite")
            manifest = reference_manifest(TESTS, method)
            elapsed = float(result.get("elapsed_s", float("nan")))
            if (
                result.get("source_sha256") != manifest["source_sha256"]
                or result.get("source_files") != manifest["source_files"]
                or result.get("protocol_sha256") != _current_hashes()["protocol_sha256"]
                or not _is_sha256(result.get("input_sha256"))
                or not _is_sha256(result.get("output_sha256"))
                or not _is_sha256(result.get("source_archive_sha256"))
                or result.get("resources", {}).get("jail_workers") != 4
                or result.get("resources", {}).get("cpus") != 4
                or not 180 <= elapsed <= 5400
            ):
                raise ValueError(
                    f"{method} lacks complete production execution evidence"
                )
            input_hashes.add(result["input_sha256"])
            metric = float(result.get("metric", float("nan")))
            if not math.isfinite(metric):
                raise ValueError(f"{method} metric is invalid")
            if method != "baseline" and result.get("validity") != 1.0:
                raise ValueError(f"{method} failed validity")
            metrics.append(metric)
        if len(input_hashes) != 1:
            raise ValueError("references did not receive identical input bytes")
        if any(
            upper - lower < TIE_TOLERANCE for lower, upper in zip(metrics, metrics[1:])
        ):
            raise ValueError("ladder ordering failed on a calibration suite")
    return rows


def _validate_audit_identity(report: dict, rows: list[dict], *, second_batch: bool = False) -> None:
    # The protocol and fixed scoring panel are unchanged. New independent
    # samples have a distinct, precommitted manifest.
    name = "audit_roots_v11_r2.json" if second_batch else "audit_roots_v11.json"
    manifest_path = TASK / "solution" / name
    manifest = _read_json(manifest_path)
    expected = manifest.get("root_fingerprints_sha256")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("audit_version") != "frontierstats-cit-v5-audit-v2"
        or report.get("audit_version") != manifest["audit_version"]
        or report.get("audit_manifest_sha256") != _sha256(manifest_path)
        or [row.get("audit_root_index") for row in rows] != list(range(5))
        or [row.get("audit_root_fingerprint_sha256") for row in rows] != expected
    ):
        raise ValueError("calibration report does not match frozen audit roots")


def _validate_native_scaffold(run: dict) -> None:
    if run.get("scaffold_mode") == "clean_single_agent":
        return
    audit_path = TESTS / "ladder/origin/native_v2_scaffold_audit.json"
    audit = _read_json(audit_path)
    expected = {
        "schema_version": 1,
        "trial_id": run.get("trial_id"),
        "scaffold_mode": "native_codex_with_aborted_readonly_child",
        "main_completed": True,
        "child_status": "interrupted",
        "child_tool_calls": 1,
        "child_tool_commands": [
            "ls -la /app && rg --files -g 'AGENTS.md' -g '*.py' -g '*.yaml' -g '*.md' /app"
        ],
        "child_write_commands": 0,
        "child_messages_to_parent": 0,
        "strict_single_agent": False,
    }
    if (
        run.get("scaffold_mode") != expected["scaffold_mode"]
        or run.get("scaffold_audit_sha256") != _sha256(audit_path)
        or any(audit.get(key) != value for key, value in expected.items())
        or len(audit.get("evidence", {})) != 2
        or any(not _is_sha256(value) for value in audit["evidence"].values())
    ):
        raise ValueError("native scaffold is unsupported or its audit is stale")


def _validate_l3_review(review: dict, l3_source: str) -> None:
    review_findings = review.get("findings")
    if (
        review.get("schema_version") != 1
        or review.get("task") != "frontierstats-shift-robust-cit"
        or review.get("decision") != "approved"
        or review.get("source_sha256") != l3_source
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
        raise ValueError("L3 independent review is missing or stale")


def _validate_agent_calibration(
    report: dict,
    image_digest: str,
    formal_sha256: str,
    l3_metric: float,
) -> None:
    current = _current_hashes()
    if current["l3_source_sha256"] == edited.V2_SHA:
        if report.get("execution_protocol") != edited.PROTOCOL:
            raise ValueError("the edited v2 source requires its own provenance")
        edited.validate_summary(
            report, sys.modules[__name__], current, image_digest, formal_sha256, l3_metric
        )
        return
    if (report.get("source_kind") == edited.KIND
            or report.get("execution_protocol") == edited.PROTOCOL
            or _sha256(TASK / "solution/L3/candidate.py") == edited.V2_SHA):
        raise ValueError("the edited route is restricted to the exact v2 installation")
    _validate_native_agent_calibration(report, image_digest, formal_sha256, l3_metric)


def _validate_native_agent_calibration(
    report: dict,
    image_digest: str,
    formal_sha256: str,
    l3_metric: float,
) -> None:
    """Bind a completed, honestly attributed source to fresh qualification.

    Failed attempts remain evidence. L3 is the strongest qualified observed
    source, so its own originating run is allowed to equal the selected source.
    """
    current = _current_hashes()
    if (
        report.get("schema_version") != 2
        or report.get("task") != "frontierstats-shift-robust-cit"
        or report.get("decision") != "passed"
        or report.get("execution_protocol") != "qualified_native_agent_sources"
        or report.get("image_digest_sha256") != image_digest
        or report.get("formal_report_sha256") != formal_sha256
        or report.get("formal_l3_metric") != l3_metric
        or any(
            report.get(key) != current[key]
            for key in (
                "generator_revision_sha256",
                "validity_reference_sha256",
                "handout_tree_sha256",
            )
        )
    ):
        raise ValueError("native source qualification is incomplete or stale")
    qualification = report.get("qualification", {})
    if (
        qualification.get("protocol_sha256") != current["protocol_sha256"]
        or not _is_sha256(qualification.get("panel_fingerprint_sha256"))
        or qualification["panel_fingerprint_sha256"]
        == final_panel.EXPECTED_PANEL_FINGERPRINT_SHA256
        or not _is_sha256(qualification.get("source_freeze_manifest_sha256"))
        or not _is_sha256(qualification.get("receipt_archive_sha256"))
        or qualification.get("generated_after_source_freeze") is not True
    ):
        raise ValueError("qualification requires a fresh panel after source freeze")
    runs = report.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("no actual native agent sources were qualified")
    selected = None
    seen = set()
    for run in runs:
        trial_id = run.get("trial_id")
        metric = run.get("qualification_metric")
        if (
            not isinstance(trial_id, str)
            or not trial_id
            or trial_id in seen
            or not isinstance(run.get("model"), str)
            or not run["model"].strip()
            or run.get("model") != run.get("observed_model")
            or not isinstance(run.get("completed_provider_generations"), int)
            or run["completed_provider_generations"] < 1
            or any(
                not _is_sha256(run.get(key))
                for key in (
                    "job_evidence_sha256",
                    "candidate_source_sha256",
                    "source_bundle_sha256",
                    "agent_trajectory_sha256",
                    "scaffold_sha256",
                    "provider_evidence_sha256",
                    "qualification_receipt_sha256",
                )
            )
            or run.get("status") != "completed"
            or run.get("qualification_cases") != final_panel.EXPECTED_CASES
            or not isinstance(metric, (int, float))
            or not math.isfinite(metric)
            or not 0 <= metric <= 1
            or not isinstance(run.get("loop_test_calls"), int)
            or not 0 <= run["loop_test_calls"] <= 10
        ):
            raise ValueError("native run lacks completed source and provider evidence")
        _validate_native_scaffold(run)
        seen.add(trial_id)
        if trial_id == report.get("selected_trial_id"):
            selected = run
    if (
        selected is None
        or selected.get("qualification_validity") != 1
        or selected.get("qualification_correctness") != 1
        or selected["source_bundle_sha256"] != current["l3_bundle_sha256"]
        or selected["candidate_source_sha256"] != current["l3_source_sha256"]
        or selected["qualification_metric"] <= 0
        or any(
            run["qualification_metric"] > selected["qualification_metric"]
            for run in runs
        )
    ):
        raise ValueError("L3 is not the strongest qualified native source")


def _validate_e2e(report: dict, image_digest: str, protocol: str) -> None:
    if (
        report.get("schema_version") != 1
        or report.get("task") != "frontierstats-shift-robust-cit"
        or report.get("decision") != "passed"
        or report.get("execution_protocol") != protocol
        or report.get("image_digest_sha256") != image_digest
        or report.get("panel_fingerprint_sha256")
        != final_panel.EXPECTED_PANEL_FINGERPRINT_SHA256
        or not _is_sha256(report.get("task_toml_sha256"))
        or report.get("evaluated_cases") != final_panel.EXPECTED_CASES
    ):
        raise ValueError(f"{protocol} evidence is incomplete or stale")
    if protocol == "production_modal_oracle":
        if (
            not _is_sha256(report.get("task_checksum_sha256"))
            or not _is_sha256(report.get("job_evidence_sha256"))
            or report.get("refs_monotonic") != 1
            or report.get("correctness") != 1
        ):
            raise ValueError("pre-sign oracle E2E did not reproduce references")
    elif protocol == "production_jailed_reference_calibration":
        if (
            not _is_sha256(report.get("formal_report_sha256"))
            or report.get("refs_monotonic") != 1
            or report.get("correctness") != 1
        ):
            raise ValueError("trusted image calibration did not reproduce references")
    elif protocol == "production_modal_nop":
        if (
            not _is_sha256(report.get("task_checksum_sha256"))
            or not _is_sha256(report.get("job_evidence_sha256"))
            or float(report.get("reward", 1.0)) != 0.0
        ):
            raise ValueError("nop E2E did not return zero")
    else:
        raise ValueError("unsupported production E2E protocol")


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def _bind_measured_installation(spec: dict, protocol_sha256: str) -> None:
    # The installed verifier checks the two file pins separately from the
    # scientific protocol. Use only the source that this release measured.
    protocol = protocol_binding(TESTS, spec)
    if protocol.pop("sha256") != protocol_sha256:
        raise ValueError("new installation differs from the measured protocol")
    repo = TASK.parents[2]
    executor = repo / "infra/coresident/candidate_exec_v2.py"
    if "COPY _task/coresident/candidate_exec_v2.py /opt/task_infra/candidate_exec.py" not in (TASK / "environment/Dockerfile").read_text():
        raise ValueError("unverified executor selection")
    manifest = _read_json(TESTS / "ladder/evidence_manifest.json")
    panel = "private/" + final_panel.PANEL_FILENAME
    matches = [item for item in manifest["files"] if item.get("install_path") == panel]
    if len(matches) != 1 or not _is_sha256(matches[0].get("sha256")):
        raise ValueError("one fixed-panel archive pin is required")
    if (TESTS / panel).exists() and _sha256(TESTS / panel) != matches[0]["sha256"]:
        raise ValueError("installed fixed panel does not match the archive pin")
    value = {"schema_version": 1, "current_protocol": protocol, "historical_protocol": protocol,
             "current_spec": {k: v for k, v in spec.items() if k != "historical_installation_binding"},
             "installed_files": {"infra/candidate_exec.py": _sha256(executor), panel: matches[0]["sha256"]}}
    relative = "ladder/current_installation_binding.json"
    _atomic_json(TESTS / relative, value)
    spec["historical_installation_binding"] = {"file": relative, "sha256": _sha256(TESTS / relative)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed-report", type=Path, required=True)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--oracle-detail", type=Path, required=True)
    parser.add_argument("--nop-detail", type=Path, required=True)
    parser.add_argument("--l3-review", type=Path, required=True)
    parser.add_argument("--agent-calibration", type=Path, required=True)
    parser.add_argument("--edited-archive", type=Path, help="Verified private readback for CIT edits only")
    parser.add_argument("--image-digest-sha256", required=True)
    parser.add_argument("--acknowledge-release", action="store_true")
    args = parser.parse_args()
    if not args.acknowledge_release:
        parser.error("release acknowledgement is required")
    image_digest = args.image_digest_sha256.removeprefix("sha256:")
    if SHA256.fullmatch(image_digest) is None:
        parser.error("image digest must be one SHA-256 value")

    fixed_report = _read_json(args.fixed_report)
    audit_report = _read_json(args.audit_report)
    fixed_rows = _validate_report(fixed_report, 1, image_digest)
    audit_rows = _validate_report(audit_report, 5, image_digest)
    agent_calibration = _read_json(args.agent_calibration)
    second_batch = agent_calibration.get("execution_protocol") == edited.PROTOCOL
    _validate_audit_identity(audit_report, audit_rows, second_batch=second_batch)
    fixed = fixed_rows[0]
    if (
        fixed.get("panel_version") != final_panel.PANEL_VERSION
        or fixed.get("panel_fingerprint_sha256")
        != final_panel.EXPECTED_PANEL_FINGERPRINT_SHA256
    ):
        raise ValueError("fixed calibration used the wrong panel")

    oracle = _read_json(args.oracle_detail)
    nop = _read_json(args.nop_detail)
    review = _read_json(args.l3_review)
    if oracle.get("execution_protocol") not in {"production_modal_oracle", "production_jailed_reference_calibration"}:
        raise ValueError("unsupported oracle evidence")
    _validate_e2e(oracle, image_digest, oracle.get("execution_protocol", ""))
    if oracle.get(
        "execution_protocol"
    ) == "production_jailed_reference_calibration" and oracle.get(
        "formal_report_sha256"
    ) != _sha256(args.fixed_report):
        raise ValueError("formal oracle evidence is not bound to the fixed report")
    _validate_e2e(nop, image_digest, "production_modal_nop")
    l3_source = _current_hashes()["l3_source_sha256"]
    _validate_l3_review(review, l3_source)
    _validate_agent_calibration(
        agent_calibration,
        image_digest,
        _sha256(args.fixed_report),
        float(fixed["L3"]["metric"]),
    )

    is_edited = l3_source == edited.V2_SHA
    if is_edited:
        edited.check_before_signing(args, agent_calibration, image_digest, sys.modules[__name__], audit_rows)
    elif args.edited_archive is not None:
        raise ValueError("unexpected edited-source archive for native signing")

    artifacts = TESTS / "ladder" / "artifacts"
    evidence_sources = {
        "fixed_calibration": args.fixed_report,
        "audit_calibration": args.audit_report,
        "oracle_e2e": args.oracle_detail,
        "nop_e2e": args.nop_detail,
        "agent_calibration": args.agent_calibration,
        "l3_independent_review": args.l3_review,
    }
    evidence_paths: dict[str, Path] = {}
    for name, source in evidence_sources.items():
        destination = artifacts / EVIDENCE_FILES[name]
        _atomic_copy(source, destination)
        evidence_paths[name] = destination

    evidence = {
        name: {
            "file": f"ladder/artifacts/{path.name}",
            "sha256": _sha256(path),
        }
        for name, path in evidence_paths.items()
    }
    current = _current_hashes()
    spec_path = TESTS / "ladder" / "spec.json"
    spec = _read_json(spec_path)
    ladder_mode = str(spec.get("ladder_mode", ""))
    if ladder_mode not in {"precomputed", "rerun"}:
        raise ValueError("unsupported ladder mode")
    for rung in RUNGS:
        audit_values = [float(row[rung]["metric"]) for row in audit_rows]
        receipt = {
            "schema_version": 1,
            "rung": rung,
            "source_sha256": current[f"{rung.lower()}_source_sha256"],
            "source_bundle_sha256": current[f"{rung.lower()}_bundle_sha256"],
            "source_files": reference_manifest(TESTS, rung)["source_files"],
            "image_digest_sha256": image_digest,
            "panel_version": final_panel.PANEL_VERSION,
            "panel_fingerprint_sha256": final_panel.EXPECTED_PANEL_FINGERPRINT_SHA256,
            "generator_revision_sha256": current["generator_revision_sha256"],
            "validity_reference_sha256": current["validity_reference_sha256"],
            "execution_hashes": current,
            "fixed_panel_metric": float(fixed[rung]["metric"]),
            "fixed_panel_validity": float(fixed[rung]["validity"]),
            "fixed_panel_elapsed_s": float(fixed[rung]["elapsed_s"]),
            "audit_root_count": len(audit_rows),
            "audit_metric_mean": sum(audit_values) / len(audit_values),
            "audit_metric_min": min(audit_values),
            "audit_metric_max": max(audit_values),
            "evidence": evidence,
        }
        if rung == "L3":
            if is_edited:
                receipt["source_kind"] = edited.KIND
                receipt["edited_rule_sha256"] = EDITED_RULE_SHA256
                receipt["edited_archive_pins_sha256"] = _sha256(edited.PINS_PATH)
            receipt["independent_review_file"] = (
                "ladder/artifacts/l3_independent_review.json"
            )
            receipt["independent_review_sha256"] = evidence["l3_independent_review"][
                "sha256"
            ]
        receipt_path = artifacts / f"{rung.lower()}_release_v1.json"
        _atomic_json(receipt_path, receipt)
        meta_path = TESTS / "ladder" / rung.lower() / "meta.yaml"
        meta = load_metadata(meta_path)
        meta["score"].update(
            {
                "value": (
                    float(fixed[rung]["metric"])
                    if ladder_mode == "precomputed"
                    else None
                ),
                "signature_sha256": _sha256(receipt_path),
                "eligible": True,
                "source_sha256": receipt["source_sha256"],
            }
        )
        meta["attributes"]["source_bundle_sha256"] = current[f"{rung.lower()}_bundle_sha256"]
        meta["attributes"]["signature_file"] = f"ladder/artifacts/{receipt_path.name}"
        meta["attributes"]["runnable_source_sha256"] = receipt["source_sha256"]
        meta["method"]["provenance"]["artifact_sha256"] = receipt["source_sha256"]
        meta["reference"]["source_definition"] = "SHA256 of the installed reference candidate.py bytes."
        meta["evidence"]["signature_definition"] = "SHA256 of the exact installed rung receipt bytes."
        meta["evidence"]["records"] = [
            "sha256:" + _sha256(path) + ":tests/" + str(path.relative_to(TESTS))
            for path in (receipt_path, *evidence_paths.values())
        ]
        meta["evidence"]["runs"] = {"count": 5, "unit": "independent full generated audit roots"}
        if rung == "L3":
            if is_edited:
                meta["method"]["provenance"] = {
                    "type": edited.KIND,
                    "artifact_sha256": receipt["source_sha256"],
                    "source_rule_sha256": EDITED_RULE_SHA256,
                    "archive_pins_sha256": receipt["edited_archive_pins_sha256"],
                }
                revision = _read_json(edited.PINS_PATH)["archives"]["freeze"]["revision"]
                meta["evidence"]["original"] = (
                    f"hf://datasets/{edited.REPOSITORY}@{revision}/archives/objects/"
                    + _read_json(edited.RULE_PATH)["pending_metadata_sha256"]
                )
            meta["method"]["provenance"]["independent_review"] = {
                "decision": "approved",
                "file": "ladder/artifacts/l3_independent_review.json",
                "sha256": evidence["l3_independent_review"]["sha256"],
            }
        write_metadata(meta_path, meta)

    spec["test_oracle"]["rung_anchors"] = {
        name: float(fixed[name]["metric"]) for name in METHODS
    }
    spec["calibration_image_digest_sha256"] = image_digest
    if second_batch:
        spec["held_out"]["release_audit_manifest_sha256"] = audit_report["audit_manifest_sha256"]
    spec["release_ready"] = True
    spec["release_blocked"] = False
    spec["release_blocker"] = ""
    _bind_measured_installation(spec, fixed_report["protocol_sha256"])
    _atomic_json(spec_path, spec)
    print("release receipts signed and runtime gate opened")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
