#!/usr/bin/env python3
"""Sign QCQP's measured H100 anchors from complete immutable-image receipts."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
import tomllib
from types import ModuleType

from sign_rerun_ladder import atomic_json, read_json, validate_provenance
from climb_bench.metadata import load_metadata, validate_metadata, write_metadata

RUNGS = ("L1", "L2", "L3")
RECEIPT = "ladder/artifacts/release-signing-v2.json"


def load_numpy_policy(task: Path) -> ModuleType:
    path = task / "tests/numpy_policy.py"
    spec = importlib.util.spec_from_file_location("qcqp_signing_numpy_policy", path)
    if spec is None or spec.loader is None:
        raise ValueError("QCQP NumPy policy module is unavailable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def source_hashes(task: Path) -> dict:
    path = task / "solution/reference_bundle.py"
    spec = importlib.util.spec_from_file_location("qcqp_signing_bundle", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    result = {}
    for rung in RUNGS:
        result[rung] = module.bundle_sha256(task / "solution", rung)
        if result[rung] != module.bundle_sha256(task / "tests/_solution", rung):
            raise ValueError(f"{rung} source mirror differs")
    result["baseline"] = hashlib.sha256(
        (task / "tests/_handout/solver.py").read_bytes()
        + (task / "tests/_handout/config.yaml").read_bytes()).hexdigest()
    return result


def validate_measurement(report: dict, spec: dict, image: str, source: str, name: str) -> tuple[float, dict]:
    if (not report.get("complete") or report.get("status") != "complete"
            or report.get("process_exit_code") != 0
            or report.get("image_digest") != image or report.get("candidate_sha256") != source
            or report.get("operation") != f"verify-{name}"
            or report.get("measurement_mode") != "published_ghcr_image_no_grader_overlay"):
        raise ValueError(f"{name} lacks a complete exact-image verifier measurement")
    count = spec["held_out"]["release_count"]
    evaluation = report["evaluation"]
    if evaluation["numpy_runtime"]["policy"] != spec["numpy_policy"]:
        raise ValueError("QCQP measurement NumPy policy differs")
    runs, details, manifest = evaluation["runs"], evaluation["details"], evaluation["manifest"]
    if evaluation.get("phase") != "final" or manifest.get("phase") != "final":
        raise ValueError(f"{name} measurement must come from the final evaluation phase")
    if (len(runs) != count or len(details) != count or len(manifest["instances"]) != count
            or any(run.get("status") != "ok" or run.get("checkpoint_count", 0) < 1 for run in runs)
            or manifest["panel_fingerprint_sha256"] != spec["held_out"]["release_panel_fingerprint_sha256"]):
        raise ValueError(f"{name} omitted or failed cases")
    if not 0 < report["wall_sec"] <= 5400:
        raise ValueError(f"{name} exceeded the full verifier deadline")
    if not 0 < evaluation.get("complete_evaluation_wall_sec", 0) <= spec["time_limit_sec"]:
        raise ValueError(f"{name} exceeded the full evaluator budget")
    numeric = report["numeric_runtime"]
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        if numeric["environment"].get(key) != "1":
            raise ValueError("QCQP numerical configuration differs")
    if not numeric["openblas_thread_pools"] or any(value != 1 for value in numeric["openblas_thread_pools"].values()):
        raise ValueError("QCQP numerical thread pools differ")
    groups = {}
    for case, detail in zip(manifest["instances"], details, strict=True):
        score = detail.get("score")
        if (not isinstance(score, (int, float)) or isinstance(score, bool)
                or not math.isfinite(score) or not 0 <= score <= 1):
            raise ValueError("invalid per-case score")
        groups.setdefault(case["profile"], []).append(score)
    if set(groups) != set(spec["held_out"]["profiles"]):
        raise ValueError("QCQP profile coverage differs")
    means = [sum(values) / len(values) for values in groups.values()]
    score = spec["aggregation"]["mean_weight"] * sum(means) / len(means) + spec["aggregation"]["worst_profile_weight"] * min(means)
    if not math.isclose(score, evaluation["metric"], abs_tol=1e-12):
        raise ValueError("QCQP class-balanced score does not recompute")
    return score, manifest


def load_measurement(path: Path) -> dict:
    report = read_json(path)
    report["raw_measurement_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if not report["numeric_runtime"]["openblas_thread_pools"]:
        if not path.name.endswith(".result.json"):
            raise ValueError("missing numerical probe for this measurement")
        prefix = path.name.removesuffix(".result.json")
        probe_path = path.with_name(prefix + ".numeric-runtime.json")
        sandbox_path = path.with_name(prefix + ".sandbox.json")
        probe, sandbox = read_json(probe_path), read_json(sandbox_path)
        if (probe["image"] != report["image_digest"]
                or probe["sandbox_id"] != sandbox["sandbox_id"]
                or sandbox["image"] != report["image_digest"]):
            raise ValueError("supplemental numerical probe belongs to another execution")
        report["numeric_runtime"]["openblas_thread_pools"] = probe["actual_openblas_thread_pools"]
        report["numeric_runtime_supplement"] = {
            **probe, "probe_sha256": hashlib.sha256(probe_path.read_bytes()).hexdigest(),
            "sandbox_receipt_sha256": hashlib.sha256(sandbox_path.read_bytes()).hexdigest(),
            "scope": "separate_read_only_probe_in_the_original_measurement_sandbox",
        }
    return report


def validate_gpu_selector(environment: dict) -> None:
    """Require the explicit single-GPU selector used by the final release."""
    if (environment.get("gpu_types") != ["H100!"]
            or type(environment.get("gpus")) is not int or environment["gpus"] != 1):
        raise ValueError("QCQP signing requires one GPU with gpu_types=['H100!']")


def sign(task: Path, measurements: dict[str, Path], *,
         evidence_prefix: str = "precomputed", receipt_file: str = RECEIPT) -> dict:
    tests = task / "tests"
    spec = read_json(tests / "ladder/spec.json")
    numpy_policy = load_numpy_policy(task)
    if spec["numpy_policy"] != numpy_policy.policy_identity():
        raise ValueError("QCQP declared NumPy policy differs from source")
    environment = tomllib.loads((task / "task.toml").read_text())["environment"]
    image = environment["docker_image"]
    if spec["ladder_mode"] != "precomputed" or re.fullmatch(r"ghcr\.io/[^@]+@sha256:[0-9a-f]{64}", image) is None:
        raise ValueError("QCQP requires an immutable GHCR precomputed image")
    validate_gpu_selector(environment)
    validate_provenance(task)
    sources = source_hashes(task)
    if re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,95}", evidence_prefix) is None:
        raise ValueError("invalid evidence prefix")
    if re.fullmatch(r"ladder/artifacts/[a-z0-9][a-z0-9_.-]{0,127}\.json", receipt_file) is None:
        raise ValueError("invalid signing receipt path")
    scores, evidence = {}, {}
    shared_manifest = None
    for name in ("baseline", *RUNGS):
        report = load_measurement(measurements[name])
        numpy_policy.validate_numpy_runtime(report["evaluation"]["numpy_runtime"])
        score, manifest = validate_measurement(report, spec, image, sources[name], name)
        if shared_manifest is None:
            shared_manifest = manifest
        elif manifest != shared_manifest:
            raise ValueError("QCQP candidate inputs or KKT certificates differ across references")
        scores[name] = score
        relative = f"ladder/artifacts/{evidence_prefix}-{name.lower()}-v2.json"
        if (tests / relative).exists() and read_json(tests / relative) != report:
            raise ValueError("evidence identity already contains another report; use a new prefix")
        atomic_json(tests / relative, report)
        evidence[name] = {"file": relative, "sha256": hashlib.sha256((tests / relative).read_bytes()).hexdigest()}
    ordered = [scores[name] for name in ("baseline", *RUNGS)] + [spec["horizon"]["value"]]
    if any(right - left <= spec["tie_tolerance"] for left, right in zip(ordered, ordered[1:])):
        raise ValueError("QCQP references are not ordered beyond the declared tolerance")
    receipt = {
        "schema_version": 2, "metric": spec["metric"], "image_digest": image,
        "numpy_policy": numpy_policy.policy_identity(),
        "panel_fingerprint_sha256": spec["held_out"]["release_panel_fingerprint_sha256"],
        "time_limit_sec_per_instance": spec["time_limit_sec_per_instance"],
        "scores": scores, "sources": {rung: sources[rung] for rung in RUNGS},
        "baseline_source_sha256": sources["baseline"], "hardware": "one NVIDIA H100",
        "evidence": evidence,
        "realized_case_and_certificate_manifest_sha256": hashlib.sha256(
            json.dumps(shared_manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "scoring_authority": "precomputed_exact_protocol_H100_measurements",
    }
    if (tests / receipt_file).exists() and read_json(tests / receipt_file) != receipt:
        raise ValueError("signature identity already exists; configure a new receipt_file")
    atomic_json(tests / receipt_file, receipt)
    digest = hashlib.sha256((tests / receipt_file).read_bytes()).hexdigest()
    for rung in RUNGS:
        canonical = tests / "ladder" / rung.lower() / "meta.yaml"
        metadata = load_metadata(canonical)
        metadata["method"]["provenance"]["artifact_sha256"] = sources[rung]
        metadata["score"].update(value=scores[rung], source_sha256=sources[rung],
                                 signature_sha256=digest, eligible=True)
        metadata["attributes"].update(status="released", signature_file=receipt_file,
                                      image_digest=image, authority="precomputed")
        metadata["reference"]["source_definition"] = f"Source binding from source_hashes() in infra/sign_qcqp_ladder.py, recorded in {receipt_file} sources.{rung}."
        metadata["evidence"]["signature_definition"] = f"SHA256 of the exact {receipt_file} receipt bytes."
        metadata["evidence"]["records"].append(f"sha256:{digest}:tests/{receipt_file}")
        metadata["evidence"]["runs"] = {"count": 1, "unit": "complete immutable-image official-panel reference measurement"}
        validate_metadata(metadata, rung=rung, mode="precomputed")
        write_metadata(canonical, metadata)
    spec["test_oracle"] = {"rung_anchors": {name.lower(): value for name, value in scores.items()},
                           "note": f"Measured on the same complete {spec['held_out']['release_count']}-case H100 evaluator; loop-test evaluates the candidate only."}
    spec.update(release_blocked=False, release_ready=True, release_blocker="", release_evidence=evidence,
                ladder_mode_justification="One H100 evaluates the candidate's full panel. Reference anchors are precomputed from the identical evaluator, cases, certificates, sources and hardware budget.")
    atomic_json(tests / "ladder/spec.json", spec)
    return {"task": task.name, "receipt_sha256": digest, "scores": scores, "calibration_image": image}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    for rung in RUNGS:
        parser.add_argument(f"--{rung.lower()}", type=Path, required=True)
    parser.add_argument("--evidence-prefix", default="precomputed")
    parser.add_argument("--receipt-file", default=RECEIPT)
    args = parser.parse_args()
    paths = {"baseline": args.baseline, **{rung: getattr(args, rung.lower()) for rung in RUNGS}}
    print(json.dumps(sign(args.task.resolve(), paths, evidence_prefix=args.evidence_prefix,
                          receipt_file=args.receipt_file), indent=2))


if __name__ == "__main__":
    main()
