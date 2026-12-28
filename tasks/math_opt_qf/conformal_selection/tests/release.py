"""Read a source-, input-, and image-bound precomputed research ladder."""
from __future__ import annotations

import hashlib
from datetime import datetime
import json
import math
import os
import stat
from pathlib import Path
import re

import yaml

from evaluation_contract import protocol_binding, sha256
from _solution import reference_bundle
import final_panel

RUNGS = ("baseline", "L1", "L2", "L3")
NUMERIC_ENVIRONMENT = {
    "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1", "OPENBLAS_CORETYPE": "Haswell",
    "NPY_DISABLE_CPU_FEATURES": "AVX512F,AVX2,FMA3",
}


import sys
sys.path.insert(0, "/opt/task_infra")
try:
    from metadata import load_metadata, validate_metadata, write_metadata
except ModuleNotFoundError:
    from climb_bench.metadata import load_metadata, validate_metadata, write_metadata


def captured_sources(tests: Path) -> dict:
    handout = {path.name: sha256(path) for path in (tests / "_handout").iterdir() if path.is_file()}
    result = {}
    for rung in RUNGS:
        manifest = dict(handout)
        if rung != "baseline":
            manifest.update({name: sha256(path) for name, path in reference_bundle.files(tests / "_solution", rung).items()})
        result[rung] = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return result



def reference_binding(tests: Path, spec: dict) -> dict:
    current = protocol_binding(tests, spec)
    declaration = spec["historical_installation_binding"]
    if declaration.get("file") != "ladder/current_installation_binding.json":
        raise ValueError("unsupported historical installation binding")
    path = tests / declaration["file"]
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > 65536:
        raise ValueError("installation binding must be a bounded regular file")
    if sha256(path) != declaration.get("sha256"):
        raise ValueError("installation binding digest mismatch")
    binding = json.loads(path.read_text())
    if (binding.get("schema_version") != 1 or binding.get("current_protocol")
            != {key: value for key, value in current.items() if key != "sha256"}):
        raise ValueError("current implementation differs from its installation binding")
    if binding.get("current_spec") != {
        key: value for key, value in spec.items() if key != "historical_installation_binding"
    }:
        raise ValueError("current ladder contract differs from its installation binding")
    historical = binding["historical_protocol"]
    if historical["contract"] != current["contract"]:
        raise ValueError("historical scientific contract differs")
    if binding.get("current_captured_sources") != captured_sources(tests):
        raise ValueError("current captured reference inputs differ")
    infra = Path(os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"))
    if sha256(infra / "candidate_exec.py") != binding["selected_executor_sha256"]:
        raise ValueError("selected private IPC executor differs")
    encoded = json.dumps(historical, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    captures = {
        rung: hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        for rung, files in binding["historical_capture_files"].items()
    }
    if set(captures) != set(RUNGS):
        raise ValueError("historical captured reference selection differs")
    return {"historical_protocol_sha256": hashlib.sha256(encoded).hexdigest(),
            "current_protocol_sha256": current["sha256"], "historical_captured_sources": captures}

def _artifact(tests: Path, relative: str) -> Path:
    if not isinstance(relative, str) or re.fullmatch(
        r"ladder/artifacts/[a-z0-9][a-z0-9_.-]{0,127}\.json", relative
    ) is None:
        raise ValueError("invalid release artifact path")
    path = tests / relative
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 8_000_000:
        raise ValueError("release evidence must be a bounded regular file")
    return path


def _digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def reference_sources(tests: Path) -> dict[str, str]:
    baseline = {name: sha256(tests / "_handout" / name) for name in ("candidate.py", "config.yaml")}
    return {"baseline": hashlib.sha256(json.dumps(baseline, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            **{rung: reference_bundle.bundle_sha256(tests / "_solution", rung) for rung in RUNGS[1:]}}


def _evaluation(result: dict, rung: str, spec: dict, captured: str, panel: str) -> float:
    value = result.get("metric")
    if (result.get("complete") is not True or result.get("execution_ok") is not True
        or result.get("source_sha256") != captured or result.get("failed_cases") != 0
        or result.get("cases") != spec["held_out"]["total_procedure_executions"]
        or result.get("primary_datasets") != spec["held_out"]["independent_primary_datasets"]
        or result.get("panel_fingerprint_sha256") != panel
        or result.get("dependency_mode") != "immutable_image_runtime"
        or any(not _digest(result.get(name)) for name in (
            "input_fingerprint_sha256", "output_fingerprint_sha256", "source_archive_sha256"))
        or isinstance(value, bool) or not isinstance(value, (int, float))
        or not math.isfinite(value) or not 0 <= value <= 1
        or not 0 < result.get("wall_sec", 0) <= spec["time_limit_sec"]):
        raise ValueError("invalid full reference evaluation")
    if rung != "baseline" and (result.get("validity") != 1 or result.get("failure_mode") != "none"):
        raise ValueError("reference failed FDR adequacy")
    workers = result.get("workers", [])
    resource = result.get("resources", {})
    count = spec["execution"]["dataset_workers"]
    if (count != 16 or spec["execution"]["cpus_per_evaluation"] != count
        or len(workers) != count or {row["worker"] for row in workers} != set(range(count))
        or len({row["cpu"] for row in workers}) != count
        or sum(row["cases"] for row in workers) != result["cases"]
        or sorted(row["cpu"] for row in workers) != resource.get("cpu_affinity")
        or resource.get("numeric_environment") != NUMERIC_ENVIRONMENT):
        raise ValueError("reference resource contract mismatch")
    return float(value)


def _batch_resources(report: dict, *, formal: bool) -> None:
    expected = [["L1"], ["L2"], ["baseline"], ["L3"]] if formal else [["L1"], ["L2"], ["L3"]]
    if report.get("execution_batches") != expected:
        raise ValueError("reference execution differs from the fixed 16-CPU schedule")
    for batch in expected:
        used = set()
        for rung in batch:
            affinity = set(report["evaluations"][rung]["resources"]["cpu_affinity"])
            if affinity & used:
                raise ValueError("concurrent reference evaluations share worker CPUs")
            used.update(affinity)
        if len(used) > 16:
            raise ValueError("reference batch exceeds the 16-CPU contract")


def _healthy(report: dict, spec: dict, sources: dict, protocol_sha: str, captures: dict,
             *, baseline: float | None = None) -> dict[str, float]:
    if report.get("complete") is not True or report.get("sources") != sources or report.get("protocol_sha256") != protocol_sha:
        raise ValueError("incomplete or stale calibration")
    evaluations = report["evaluations"]
    if set(evaluations) != set(RUNGS if baseline is None else RUNGS[1:]):
        raise ValueError("formal runs measure four anchors; audits rerun exactly three references")
    fingerprints = set()
    scores = {} if baseline is None else {"baseline": baseline}
    for rung, result in evaluations.items():
        scores[rung] = _evaluation(result, rung, spec, captures[rung], report["panel_fingerprint_sha256"])
        fingerprints.add(result["input_fingerprint_sha256"])
    _batch_resources(report, formal=baseline is None)
    if len(fingerprints) != 1:
        raise ValueError("references were evaluated on different inputs")
    values = [scores[name] for name in RUNGS] + [spec["horizon"]["value"]]
    if not all(right - left > spec["tie_tolerance"] for left, right in zip(values, values[1:])):
        raise ValueError("reference identities do not have strict measured ordering")
    return scores


def _formal_fingerprint(tests: Path) -> str:
    """Compare against the actual final panel after validating the protected input."""
    path = tests / "private" / final_panel.PANEL_FILENAME
    return final_panel.load_release_panel(path).fingerprint_sha256


def validate_qualification(tests: Path, spec: dict, sources: dict, promotion: dict) -> None:
    if (promotion.get("schema_version") != 2 or promotion.get("accepted") is not True
        or promotion.get("sources") != sources or promotion.get("native_source_verified") is not True):
        raise ValueError("native method has not passed independent qualification")
    native = promotion.get("native", {})
    expected = {name: sha256(path) for name, path in reference_bundle.files(tests / "_solution", "L3").items()}
    if (native.get("source_files") != expected or native.get("canonical_model") != "gpt-6-astra"
        or native.get("requested_route") != "gpt-6-astra" or native.get("reasoning_effort") != "max"
        or native.get("identity_scope") != "gateway_declared_model_and_observed_request_effort"
        or native.get("source_scope") != "exact_native_final_source_lineage"
        or native.get("source_generations_verified") is not True
        or native.get("source_reconstruction_complete") is not True
        or native.get("final_config_matches_native_readback") is not True
        or native.get("executed_source_matches_final_artifact") is not True
        or native.get("same_sandbox_provider_and_final") is not True
        or native.get("observer_cleanup_complete") is not True
        or type(native.get("completed_generation_count")) is not int
        or native["completed_generation_count"] < 1
        or any(not _digest(native.get(name)) for name in (
            "provider_summary_sha256", "adapter_sha256", "final_audit_sha256", "source_archive_sha256",
            "collection_sha256", "source_origin_sha256", "source_lineage_review_sha256"))):
        raise ValueError("native identity or submitted-source provenance is incomplete")
    confirmation = promotion.get("independent_confirmation", {})
    fingerprint = confirmation.get("panel_fingerprint_sha256")
    if (confirmation.get("complete") is not True or not _digest(fingerprint)
        or fingerprint == _formal_fingerprint(tests)
        or set(confirmation.get("evaluations", {})) != set(RUNGS[1:])
        or any(not _digest(confirmation.get(name)) for name in (
            "plan_sha256", "report_sha256", "evidence_archive_sha256"))
        or confirmation.get("raw_evidence_independently_verified") is not True):
        raise ValueError("independent qualification panel is incomplete or reused")
    captures = reference_binding(tests, spec)["historical_captured_sources"]
    values, inputs = [], set()
    for rung in RUNGS[1:]:
        result = confirmation["evaluations"][rung]
        values.append(_evaluation(result, rung, spec, captures[rung], fingerprint))
        inputs.add(result["input_fingerprint_sha256"])
    _batch_resources(confirmation, formal=False)
    if len(inputs) != 1 or not all(right - left > spec["tie_tolerance"] for left, right in zip(values, values[1:])):
        raise ValueError("independent qualification did not separate the fixed references")


def load_release(tests: Path, spec: dict, sources: dict) -> dict:
    if spec.get("release_blocked", True) or spec.get("ladder_mode") != "precomputed":
        raise ValueError("this precomputed ladder is not signed for release")
    signing = spec["signing"]
    path = _artifact(tests, signing["file"])
    signature = sha256(path)
    if signature != signing.get("sha256"):
        raise ValueError("release receipt digest mismatch")
    receipt = json.loads(path.read_text())
    identity = reference_binding(tests, spec)
    protocol_sha = identity["historical_protocol_sha256"]
    if (receipt.get("schema_version") != 1 or receipt.get("ladder_mode") != "precomputed"
        or receipt.get("sources") != sources or receipt.get("protocol_sha256") != protocol_sha
        or receipt.get("metric") != spec["metric"]
        or not re.fullmatch(r"ghcr\.io/[^@]+@sha256:[0-9a-f]{64}", str(receipt.get("calibration_image", "")))):
        raise ValueError("release source/protocol/image binding mismatch")
    commitment = receipt["plan"]
    plan_path = _artifact(tests, commitment["file"])
    if sha256(plan_path) != commitment["sha256"]:
        raise ValueError("preregistration digest mismatch")
    plan = json.loads(plan_path.read_text())
    panel_names = {"formal", *(f"audit-{index}" for index in range(1, 6))}
    if (plan.get("schema_version") != 1 or plan.get("purpose") != "formal_release_calibration"
        or plan.get("sources") != sources or plan.get("protocol_sha256") != protocol_sha
        or plan.get("image_digest") != receipt["calibration_image"]
        or set(plan.get("panels", {})) != panel_names
        or any(not _digest(value) for value in plan["panels"].values())
        or len(set(plan["panels"].values())) != 6
        or plan.get("cpu_request") != 16 or plan.get("cpu_limit") != 16
        or plan.get("baseline_measurements") != 1 or plan.get("audit_rungs") != list(RUNGS[1:])):
        raise ValueError("invalid reference preregistration")
    registered = datetime.fromisoformat(plan["created_utc"])
    if registered.tzinfo is None:
        raise ValueError("preregistration requires an explicit timezone")
    qualification = receipt["qualification"]
    qualification_path = _artifact(tests, qualification["file"])
    if sha256(qualification_path) != qualification["sha256"]:
        raise ValueError("native method qualification digest mismatch")
    promotion = json.loads(qualification_path.read_text())
    validate_qualification(tests, spec, sources, promotion)
    if promotion["independent_confirmation"]["panel_fingerprint_sha256"] in plan["panels"].values():
        raise ValueError("independent confirmation was reused in the calibration plan")
    reports = {}
    for key, evidence in receipt["evidence"].items():
        artifact = _artifact(tests, evidence["file"])
        if sha256(artifact) != evidence["sha256"]:
            raise ValueError("calibration evidence digest mismatch")
        reports[key] = json.loads(artifact.read_text())
        report = reports[key]
        if (report.get("image_digest") != receipt["calibration_image"]
            or report.get("panel") != key or report.get("plan_sha256") != commitment["sha256"]
            or report.get("panel_fingerprint_sha256") != plan["panels"].get(key)
            or not registered <= datetime.fromisoformat(report["started_utc"]) <= datetime.fromisoformat(report["finished_utc"])):
            raise ValueError("calibration differs from its preregistration")
    if set(reports) != panel_names:
        raise ValueError("one formal panel and five independent audits are required")
    captures = reference_binding(tests, spec)["historical_captured_sources"]
    scores = _healthy(reports["formal"], spec, sources, protocol_sha, captures)
    if reports["formal"]["panel_fingerprint_sha256"] != _formal_fingerprint(tests):
        raise ValueError("formal calibration used a different protected panel")
    # The three audit references share their audit inputs. Baseline retains its
    # formal measurement and is not represented as an audit-panel execution.
    fingerprints = {reports["formal"]["panel_fingerprint_sha256"]}
    for key, report in reports.items():
        if key == "formal":
            continue
        _healthy(report, spec, sources, protocol_sha, captures, baseline=scores["baseline"])
        fingerprints.add(report["panel_fingerprint_sha256"])
    if len(fingerprints) != 6 or receipt.get("scores") != scores:
        raise ValueError("audits must use distinct panels with an unchanged formal ladder")
    if spec["baseline"]["value"] != scores["baseline"]:
        raise ValueError("starter anchor differs from its formal measurement")
    for rung in RUNGS:
        meta = load_metadata(tests / "ladder" / rung.lower() / "meta.yaml")
        if not meta["score"]["eligible"] or meta.get("score") != {
            "value": scores[rung], "source_sha256": sources[rung], "signature_sha256": signature, "eligible": True
        }:
            raise ValueError("reference metadata does not match its signed measurement")
    return {"scores": scores, "receipt": receipt,
            "reference_binding": {key: identity[key] for key in ("historical_protocol_sha256", "current_protocol_sha256")},
            "formal_input_fingerprint_sha256": reports["formal"]["evaluations"]["L1"]["input_fingerprint_sha256"]}
