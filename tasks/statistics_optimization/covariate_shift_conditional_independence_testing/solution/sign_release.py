#!/usr/bin/env python3
"""Validate release evidence, emit rung receipts, and open the runtime gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
TESTS = TASK / "tests"
sys.path.insert(0, str(TESTS))

import final_panel  # noqa: E402

SHA256 = re.compile(r"[0-9a-f]{64}")
GIT_REVISION = re.compile(r"[0-9a-f]{40}")
ARCHIVE_REPOSITORY = "Jakumetsu/the-climb-bench-eval"
RUNGS = ("L1", "L2", "L3")
METHODS = ("baseline", *RUNGS)
ORACLE_PROTOCOLS = (
    "production_modal_oracle",
    "trusted_image_reference_calibration",
)
TASK_NAME = "frontierstats-covariate-shift-cit-extension"
AUDIT_VERSION = "frontierstats-covariate-shift-cit-l2-audit-v4-independent-seeds"
TIE_TOLERANCE = 0.01
FIXED_HISTORY_SHA256 = "246839f69bd1960073c4d05cf6bf4e1291bc51e5596b63e25bcbfd49bad25bc9"
EVIDENCE_FILES = {
    "fixed_calibration": "release_fixed_v1.json",
    "audit_calibration": "release_audit_v1.json",
    "oracle_e2e": "oracle_e2e_v1.json",
    "nop_e2e": "nop_e2e_v1.json",
    "agent_calibration": "agent_calibration_v1.json",
    "l3_independent_review": "l3_independent_review.json",
}
SHARED_RECORD_KEYS = (
    "agent_calibration",
    "audit_calibration",
    "fixed_calibration",
    "nop_e2e",
    "oracle_e2e",
)


sys.path.insert(0, "/opt/task_infra")
try:
    from metadata import load_metadata, write_metadata
except ModuleNotFoundError:
    from climb_bench.metadata import load_metadata, write_metadata


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _archive_uri(revision: str, digest: str) -> str:
    return f"hf://datasets/{ARCHIVE_REPOSITORY}@{revision}/archives/objects/{digest}"


def _canonical_json_bytes(value: dict) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")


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


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def _atomic_json(path: Path, value: dict) -> None:
    _atomic_bytes(path, _canonical_json_bytes(value))


def _expected_held_out() -> dict[str, object]:
    manifest_path = TASK / "solution" / "audit_roots_v4.json"
    manifest = _read_json(manifest_path)
    roots = manifest.get("root_fingerprints_sha256")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("audit_version") != AUDIT_VERSION
        or not isinstance(roots, list)
        or len(roots) != 5
    ):
        raise ValueError("audit root manifest is invalid")
    return {
        "release_audit_manifest_sha256": _sha256(manifest_path),
        "release_audit_roots": len(roots),
        "release_audit_version": manifest["audit_version"],
        "release_panel_blocks": final_panel.PANEL_BLOCKS,
        "release_panel_fingerprint_sha256": final_panel.EXPECTED_PANEL_FINGERPRINT_SHA256,
        "release_panel_version": final_panel.PANEL_VERSION,
        "suite_version": final_panel.SUITE_VERSION,
    }


def _current_hashes() -> dict[str, str]:
    if (
        _sha256(TESTS / "metrics.py") != _sha256(TESTS / "_handout" / "metrics.py")
        or _sha256(TESTS / "contract.py") != _sha256(TESTS / "_handout" / "contract.py")
    ):
        raise ValueError("grader metrics.py/contract.py drifted from tests/_handout")
    values = {
        "generator_revision_sha256": _sha256(TESTS / "hidden_generator.py"),
        "validity_reference_sha256": _sha256(TESTS / "validity_reference.json"),
        "handout_tree_sha256": _tree_sha256(TESTS / "_handout"),
        "scoring_tree_sha256": _tree_sha256(TESTS / "pipeline"),
        "final_panel_loader_sha256": _sha256(TESTS / "final_panel.py"),
        "ladder_spec_sha256": _sha256(TESTS / "ladder" / "spec.json"),
        "calibration_runner_sha256": _sha256(TASK / "solution" / "run_calibration.py"),
        "baseline_source_sha256": _sha256(TESTS / "_handout" / "candidate.py"),
    }
    for rung in RUNGS:
        values[f"{rung.lower()}_source_sha256"] = _sha256(
            TESTS / "_solution" / rung / "candidate.py"
        )
    return values


def _validate_report(report: dict, expected_rows: int, image_digest: str) -> list[dict]:
    if (
        report.get("schema_version") != 1
        or report.get("task") != TASK_NAME
        or report.get("execution_protocol") != "trusted_image_reference_calibration"
        or report.get("scoring_mode") != "strict_reference"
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
            metric = float(result.get("metric", float("nan")))
            if not math.isfinite(metric):
                raise ValueError(f"{method} metric is invalid")
            if method != "baseline" and result.get("validity") != 1.0:
                raise ValueError(f"{method} failed validity")
            metrics.append(metric)
        if any(
            upper - lower < TIE_TOLERANCE for lower, upper in zip(metrics, metrics[1:])
        ):
            raise ValueError("ladder ordering failed on a calibration suite")
    return rows


def _validate_audit_identity(report: dict, rows: list[dict], *, second_batch: bool = False) -> None:
    # The protocol and fixed scoring panel are unchanged. New independent
    # samples have a distinct, precommitted manifest.
    name = "audit_roots_v4_r2.json" if second_batch else "audit_roots_v4.json"
    manifest_path = TASK / "solution" / name
    manifest = _read_json(manifest_path)
    expected = manifest.get("root_fingerprints_sha256")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("audit_version") != AUDIT_VERSION
        or report.get("audit_version") != manifest["audit_version"]
        or report.get("audit_manifest_sha256") != _sha256(manifest_path)
        or [row.get("audit_root_index") for row in rows] != list(range(5))
        or [row.get("audit_root_fingerprint_sha256") for row in rows] != expected
    ):
        raise ValueError("calibration report does not match frozen audit roots")


def _history_digest(runs: list[dict], current: dict[str, str]) -> str:
    # Pin the full retrospective cohort together with the original scientific contract.
    material = {
        key: current[key]
        for key in (
            "generator_revision_sha256", "validity_reference_sha256",
            "handout_tree_sha256", "scoring_tree_sha256", "final_panel_loader_sha256",
        )
    }
    blob = json.dumps(
        {"scientific_contract": material, "runs": runs},
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def _validate_fixed_history(runs: list[dict], current: dict[str, str]) -> None:
    if not isinstance(runs, list) or len(runs) != 8:
        raise ValueError("fixed reference requires the complete eight-model cohort")
    for run in runs:
        if (
            not isinstance(run, dict)
            or run.get("cases") != final_panel.EXPECTED_CASES
            or run.get("panel_fingerprint_sha256") != final_panel.EXPECTED_PANEL_FINGERPRINT_SHA256
            or run.get("correctness") != 1
            or run.get("strict_validity") not in (0, 1)
            or type(run.get("agent_metric")) not in (int, float)
            or not 0 <= run["agent_metric"] <= 1
            or not _is_sha256(run.get("evidence_sha256"))
            or not _is_sha256(run.get("trajectory_sha256"))
        ):
            raise ValueError("incomplete or mismatched fixed-panel result")
    for key in ("model", "trial_id", "evidence_sha256", "trajectory_sha256"):
        if any(not isinstance(r.get(key), str) or not r[key].strip() for r in runs):
            raise ValueError(f"missing cohort {key}")
        if len({r[key] for r in runs}) != len(runs):
            raise ValueError(f"duplicate cohort {key}")
    if _history_digest(runs, current) != FIXED_HISTORY_SHA256:
        raise ValueError("fixed-panel cohort or scientific contract changed")


def _validate_agent_calibration(
    report: dict,
    image_digest: str,
    formal_sha256: str,
    l3_metric: float,
) -> None:
    current = _current_hashes()
    if (
        report.get("schema_version") != 1
        or report.get("task") != TASK_NAME
        or report.get("decision") != "passed"
        or report.get("execution_protocol") not in {
            "production_jailed_external_agent_vm_fixed_panel",
            "retrospective_fixed_reference_v1",
        }
        or report.get("image_digest_sha256") != image_digest
        or report.get("formal_report_sha256") != formal_sha256
        or report.get("generator_revision_sha256")
        != current["generator_revision_sha256"]
        or report.get("validity_reference_sha256")
        != current["validity_reference_sha256"]
        or report.get("handout_tree_sha256") != current["handout_tree_sha256"]
        or report.get("scoring_tree_sha256") != current["scoring_tree_sha256"]
        or report.get("panel_fingerprint_sha256")
        != final_panel.EXPECTED_PANEL_FINGERPRINT_SHA256
        or report.get("task_toml_sha256") != _sha256(TASK / "task.toml")
    ):
        raise ValueError("agent calibration provenance is incomplete or stale")
    runs = report.get("runs")
    if report["execution_protocol"] == "retrospective_fixed_reference_v1":
        # The fixed reference is qualified by independent full-suite runs.
        # Historical outcomes, including validity failures, are descriptive.
        _validate_fixed_history(runs, current)
        return
    if not isinstance(runs, list) or len(runs) < 3:
        raise ValueError("three-agent calibration did not pass")
    models: set[str] = set()
    trials: set[str] = set()
    evidence_hashes: set[str] = set()
    for run in runs:
        if not isinstance(run, dict):
            raise ValueError("agent calibration run is malformed")
        model = run.get("model")
        trial_id = run.get("trial_id")
        evidence_sha = run.get("job_evidence_sha256")
        metric = run.get("agent_metric")
        if (
            not isinstance(model, str)
            or not model.strip()
            or not isinstance(trial_id, str)
            or not trial_id.strip()
            or not _is_sha256(evidence_sha)
            or not _is_sha256(run.get("editable_artifact_sha256"))
            or not _is_sha256(run.get("candidate_source_sha256"))
            or run.get("status") != "completed"
            or run.get("correctness") != 1
            or run.get("strict_validity") != 1
            or not isinstance(metric, (int, float))
            or not math.isfinite(float(metric))
            or not 0.0 <= float(metric) <= 1.0
            or not isinstance(run.get("loop_test_calls"), int)
            or not 0 <= run["loop_test_calls"] <= 10
        ):
            raise ValueError("agent calibration run lacks production evidence")
        if float(metric) >= l3_metric - TIE_TOLERANCE:
            raise ValueError("agent calibration exceeded the L3 ceiling")
        models.add(model)
        trials.add(trial_id)
        evidence_hashes.add(evidence_sha)
    if len(models) < 3 or len(trials) < 3 or len(evidence_hashes) < 3:
        raise ValueError(
            "agent calibration must contain three distinct models and jobs"
        )


def _validate_e2e(report: dict, image_digest: str, protocol: str) -> None:
    if (
        report.get("schema_version") != 1
        or report.get("task") != TASK_NAME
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
    elif protocol == "trusted_image_reference_calibration":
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


def _validate_oracle_e2e(
    report: dict, image_digest: str, fixed_report_sha256: str
) -> None:
    protocol = report.get("execution_protocol")
    if protocol not in ORACLE_PROTOCOLS:
        raise ValueError("oracle E2E evidence has an unsupported execution protocol")
    _validate_e2e(report, image_digest, protocol)
    if (
        protocol == "trusted_image_reference_calibration"
        and report.get("formal_report_sha256") != fixed_report_sha256
    ):
        raise ValueError("formal oracle evidence is not bound to the fixed report")


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed-report", type=Path, required=True)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--oracle-detail", type=Path, required=True)
    parser.add_argument("--nop-detail", type=Path, required=True)
    parser.add_argument("--l3-review", type=Path, required=True)
    parser.add_argument("--agent-calibration", type=Path, required=True)
    parser.add_argument("--image-digest-sha256", required=True)
    parser.add_argument("--archive-revision", default="")
    parser.add_argument("--stage-artifacts-dir", type=Path)
    parser.add_argument("--acknowledge-release", action="store_true")
    args = parser.parse_args(argv)
    if not args.acknowledge_release and args.stage_artifacts_dir is None:
        parser.error(
            "provide --stage-artifacts-dir to stage evidence or "
            "--acknowledge-release --archive-revision <sha> to open the release gate"
        )
    archive_revision = args.archive_revision.strip()
    if args.acknowledge_release and GIT_REVISION.fullmatch(archive_revision) is None:
        parser.error(
            "--archive-revision must be a 40-character archive commit SHA when opening the release gate"
        )
    image_digest = args.image_digest_sha256.removeprefix("sha256:")
    if SHA256.fullmatch(image_digest) is None:
        parser.error("image digest must be one SHA-256 value")

    spec_path = TESTS / "ladder" / "spec.json"
    spec = _read_json(spec_path)
    ladder_mode = str(spec.get("ladder_mode", ""))
    if ladder_mode != "precomputed":
        raise ValueError(f"unsupported ladder mode: {ladder_mode}")
    expected_held_out = _expected_held_out()
    held_out = spec.get("held_out")
    if not isinstance(held_out, dict) or any(
        held_out.get(key) != value for key, value in expected_held_out.items()
    ):
        raise ValueError(
            "ladder/spec.json held_out fields do not match audit_roots_v4.json and final_panel.py"
        )

    fixed_report = _read_json(args.fixed_report)
    audit_report = _read_json(args.audit_report)
    fixed_rows = _validate_report(fixed_report, 1, image_digest)
    audit_rows = _validate_report(audit_report, 5, image_digest)
    agent_calibration = _read_json(args.agent_calibration)
    second_batch = agent_calibration.get("execution_protocol") == "retrospective_fixed_reference_v1"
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
    fixed_report_sha256 = _sha256(args.fixed_report)
    _validate_oracle_e2e(oracle, image_digest, fixed_report_sha256)
    _validate_e2e(nop, image_digest, "production_modal_nop")
    current = _current_hashes()
    l3_source = current["l3_source_sha256"]
    review_findings = review.get("findings")
    if (
        review.get("schema_version") != 1
        or review.get("task") != TASK_NAME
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
    _validate_agent_calibration(
        agent_calibration,
        image_digest,
        fixed_report_sha256,
        float(fixed["L3"]["metric"]),
    )

    evidence_sources = {
        "fixed_calibration": args.fixed_report,
        "audit_calibration": args.audit_report,
        "oracle_e2e": args.oracle_detail,
        "nop_e2e": args.nop_detail,
        "agent_calibration": args.agent_calibration,
        "l3_independent_review": args.l3_review,
    }
    artifact_blobs: dict[str, tuple[str, bytes]] = {}
    evidence: dict[str, dict[str, str]] = {}
    for name, source in evidence_sources.items():
        data = source.read_bytes()
        digest = _sha256_bytes(data)
        install_path = f"ladder/artifacts/{EVIDENCE_FILES[name]}"
        artifact_blobs[install_path] = (digest, data)
        evidence[name] = {"file": install_path, "sha256": digest}

    receipts: dict[str, tuple[str, dict, bytes]] = {}
    for rung in RUNGS:
        audit_values = [float(row[rung]["metric"]) for row in audit_rows]
        receipt = {
            "schema_version": 1,
            "rung": rung,
            "source_sha256": current[f"{rung.lower()}_source_sha256"],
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
            receipt["independent_review_file"] = (
                "ladder/artifacts/l3_independent_review.json"
            )
            receipt["independent_review_sha256"] = evidence["l3_independent_review"][
                "sha256"
            ]
        encoded = _canonical_json_bytes(receipt)
        digest = _sha256_bytes(encoded)
        install_path = f"ladder/artifacts/{rung.lower()}_release_v1.json"
        artifact_blobs[install_path] = (digest, encoded)
        receipts[rung] = (digest, receipt, encoded)

    if args.stage_artifacts_dir is not None:
        objects_dir = args.stage_artifacts_dir / "archives" / "objects"
        for digest, data in artifact_blobs.values():
            _atomic_bytes(objects_dir / digest, data)

    if not args.acknowledge_release:
        print(
            json.dumps(
                {
                    "staged_objects": len(artifact_blobs),
                    "stage_dir": str(args.stage_artifacts_dir),
                    "release_gate_opened": False,
                },
                sort_keys=True,
            )
        )
        return 0

    # Clear any local files at manifest install paths so staging never collides.
    artifacts_dir = TESTS / "ladder" / "artifacts"
    for install_path in artifact_blobs:
        local_path = TESTS / install_path
        if local_path.is_file() or local_path.is_symlink():
            local_path.unlink()
    if artifacts_dir.is_dir() and not any(artifacts_dir.iterdir()):
        artifacts_dir.rmdir()
    for install_path in artifact_blobs:
        if (TESTS / install_path).exists():
            raise ValueError(
                f"local artifact path collides with evidence manifest: {install_path}"
            )

    manifest_path = TESTS / "ladder" / "evidence_manifest.json"
    if manifest_path.is_file():
        existing_repo = _read_json(manifest_path).get("repository")
        if existing_repo != ARCHIVE_REPOSITORY:
            raise ValueError(f"unsupported evidence archive repository: {existing_repo}")
    manifest = {
        "schema_version": 2,
        "repository": ARCHIVE_REPOSITORY,
        "revision": archive_revision,
        "files": sorted(
            (
                {
                    "bytes": len(data),
                    "install_path": install_path,
                    "path": f"archives/objects/{digest}",
                    "sha256": digest,
                }
                for install_path, (digest, data) in artifact_blobs.items()
            ),
            key=lambda item: item["install_path"],
        ),
    }
    _atomic_json(manifest_path, manifest)

    shared_records = [
        _archive_uri(archive_revision, evidence[key]["sha256"])
        for key in SHARED_RECORD_KEYS
    ]
    for rung in RUNGS:
        receipt_sha, receipt, _ = receipts[rung]
        meta_path = TESTS / "ladder" / rung.lower() / "meta.yaml"
        meta = load_metadata(meta_path)
        meta["score"].update(
            {
                "value": float(fixed[rung]["metric"]),
                "signature_sha256": receipt_sha,
                "eligible": True,
                "source_sha256": receipt["source_sha256"],
            }
        )
        meta["attributes"]["runnable_source_sha256"] = receipt["source_sha256"]
        meta["attributes"]["signature_file"] = (
            f"ladder/artifacts/{rung.lower()}_release_v1.json"
        )
        record_uris = [_archive_uri(archive_revision, receipt_sha), *shared_records]
        if rung == "L3":
            review_sha = evidence["l3_independent_review"]["sha256"]
            record_uris.insert(4, _archive_uri(archive_revision, review_sha))
            meta["method"]["provenance"]["independent_review"] = {
                "decision": "approved",
                "file": "ladder/artifacts/l3_independent_review.json",
                "sha256": review_sha,
            }
        meta["evidence"]["signature_definition"] = (
            "SHA256 of the original release receipt bytes at "
            f"{_archive_uri(archive_revision, receipt_sha)}"
        )
        meta["evidence"]["records"] = record_uris
        meta["evidence"]["runs"] = {"count": len(audit_rows), "unit": "independent full generated audit roots"}
        meta["method"]["provenance"]["artifact_sha256"] = receipt["source_sha256"]
        meta["reference"]["source_definition"] = "SHA256 of the installed reference candidate.py bytes."
        write_metadata(meta_path, meta)

    l4_meta_path = TESTS / "ladder" / "l4" / "meta.yaml"
    if l4_meta_path.is_file():
        l4_meta = load_metadata(l4_meta_path)
        l4_meta["evidence"]["records"] = list(shared_records)
        write_metadata(l4_meta_path, l4_meta)

    spec.setdefault("held_out", {}).update(expected_held_out)
    spec.setdefault("test_oracle", {})["rung_anchors"] = {
        name: float(fixed[name]["metric"]) for name in METHODS
    }
    spec["calibration_image_digest_sha256"] = image_digest
    if second_batch:
        spec["held_out"]["release_audit_manifest_sha256"] = audit_report["audit_manifest_sha256"]
    spec["release_ready"] = True
    spec["release_blocked"] = False
    spec["release_blocker"] = ""
    _atomic_json(spec_path, spec)
    print("release receipts signed, manifest updated, and runtime gate opened")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
