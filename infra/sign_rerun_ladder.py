#!/usr/bin/env python3
"""Sign CPU ladders from immutable-image baseline, formal and audit evidence.

Schema 4 fixes the measured release baseline and reruns L1/L2/L3 at final.
Schema 3 remains available for historical contracts with a live starter.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import tomllib

INFRA = Path(__file__).resolve().parent / "coresident"
sys.path.insert(0, str(INFRA.parents[1] / "src"))
sys.path.insert(0, str(INFRA))
os.environ["TASK_INFRA_DIR"] = str(INFRA)
import rerun_ladder as runtime  # noqa: E402
from climb_bench.metadata import load_metadata, validate_metadata, write_metadata  # noqa: E402

SHA256 = re.compile(r"[0-9a-f]{64}")
IMAGE = re.compile(r"ghcr\.io/[^@]+@sha256:[0-9a-f]{64}")
AUDIT_COUNT = 5


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected one JSON object: {path}")
    return value


def atomic_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(value)
    os.replace(temporary, path)


def atomic_json(path: Path, value: dict) -> None:
    atomic_bytes(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def source_hashes(task: Path) -> dict[str, str]:
    tests = task / "tests"
    if (tests / "_solution" / "reference_bundle.py").exists():
        path = tests / "_solution" / "reference_bundle.py"
        spec = importlib.util.spec_from_file_location("reference_bundle_signing", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        result = {rung: module.bundle_sha256(tests / "_solution", rung)
                  for rung in runtime.RUNGS}
        if (tests / "_handout" / "optimizer.py").exists():
            result["baseline"] = hashlib.sha256(
                (tests / "_handout" / "optimizer.py").read_bytes()
                + (tests / "_handout" / "config.yaml").read_bytes()).hexdigest()
        else:
            result["baseline"] = runtime.sha256(tests / "_handout" / "candidate.py")
        for rung in runtime.RUNGS:
            if module.bundle_sha256(task / "solution", rung) != result[rung]:
                raise ValueError(f"{rung} canonical source differs from the image mirror")
        return result
    result = {"baseline": runtime.sha256(tests / "_handout" / "candidate.py")}
    for rung in runtime.RUNGS:
        result[rung] = runtime.sha256(tests / "_solution" / rung / "candidate.py")
        if runtime.sha256(task / "solution" / rung / "candidate.py") != result[rung]:
            raise ValueError(f"{rung} canonical source differs from the image mirror")
    return result


def validate_provenance(task: Path) -> None:
    for rung in runtime.RUNGS:
        metadata = load_metadata(task / "tests" / "ladder" / rung.lower() / "meta.yaml")
        provenance = metadata["method"]["provenance"]
        if rung == "L3":
            if not str(provenance.get("type", "")).startswith("agent_reference"):
                raise ValueError("L3 requires actual agent provenance")
            if not provenance.get("model") or not provenance.get("date"):
                raise ValueError("L3 requires the producing agent model and date")
        elif not any(provenance.get(key) for key in ("doi", "paper", "paper_title", "citation")):
            raise ValueError(f"{rung} requires a published human-method citation")


def validate_numeric_runtime(report: dict) -> None:
    numeric = report["numeric_runtime"]
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        if numeric["environment"].get(key) != "1":
            raise ValueError("unexpected numerical runtime configuration")
    pools = numeric.get("openblas_thread_pools", {})
    if not pools or any(value != 1 for value in pools.values()):
        raise ValueError("numeric libraries were not measured with one thread")


def validate_baseline_report(report: dict, task: Path, spec: dict, sources: dict,
                             protocol: dict, measurement_sha256: str) -> dict:
    """Require an actual official-panel starter measurement, including screening."""
    if (
        not runtime.fixed_baseline_mode(spec)
        or report.get("evidence_schema_version") != 2
        or report.get("execution_protocol") != "published_image_release_baseline_candidate_only"
        or report.get("operation") != "baseline-calibration"
        or report.get("complete") is not True or report.get("status") != "complete"
        or report.get("process_exit_code") != 0
        or IMAGE.fullmatch(str(report.get("image_digest", ""))) is None
        or SHA256.fullmatch(measurement_sha256) is None
        or report.get("sources") != sources or report.get("protocol") != protocol
        or report.get("candidate_sha256") != sources["baseline"]
    ):
        raise ValueError("baseline measurement source/protocol binding is incomplete")
    statistics = (task / "tests/metrics.py").exists()
    expected_cases = int(spec["held_out"]["cases"] if statistics else spec["held_out"]["release_count"])
    public_cases = spec["held_out"].get("public_cases", 80) if statistics else 0
    if report.get("evaluation_budget") != {
        "time_limit_sec": spec["time_limit_sec"], "expected_cases": expected_cases,
        "public_cases": public_cases,
    }:
        raise ValueError("baseline evaluator budget differs from the release contract")
    requested = report.get("requested_resources", {})
    resources = report.get("candidate_resources", {})
    if (
        requested.get("cpus") != 4 or requested.get("memory_mb") != 16384
        or requested.get("gpu") is not None
        or len(resources.get("cpu_affinity", [])) != 4
        or resources.get("affinity_enforcement") != "seccomp_deny_sched_setaffinity"
    ):
        raise ValueError("baseline requires one enforced four-CPU arm")
    row = report["candidate_summary"]
    value = row.get("metric")
    if (not isinstance(value, (int, float)) or isinstance(value, bool)
            or not math.isfinite(value) or not 0 <= value <= 1):
        raise ValueError("baseline measurement has an invalid score")
    screened = (statistics and not row.get("complete")
                and row.get("failure_mode") == "F3_degenerate"
                and row.get("execution_ok") and value == 0)
    if not screened:
        if not row.get("complete") or row.get("cases") != expected_cases:
            raise ValueError("baseline did not complete its full panel")
        if statistics and (row.get("public_cases") != public_cases
                           or row.get("failure_mode") not in {"pass", "F3_degenerate"}):
            raise ValueError("baseline did not pass its statistical evaluation")
    if row.get("validity") != 1 or (statistics and row.get("strict_validity") != 1):
        raise ValueError("baseline did not pass strict validity")
    if not statistics and row.get("failed_cases") != 0:
        raise ValueError("baseline contains failed mathematical cases")
    if (not 0 < float(row.get("wall_sec", 0)) <= float(spec["time_limit_sec"])
            or not 0 < float(report.get("wall_sec", 0)) <= 5400):
        raise ValueError("baseline measurement exceeded its deadline")
    inputs = report.get("runtime_inputs")
    expected_files = {"private/evaluation_instances.json"} if (task / "tests/fixed_suite.py").exists() else set()
    if (not isinstance(inputs, dict) or set(inputs) != expected_files
            or any(SHA256.fullmatch(str(value)) is None for value in inputs.values())):
        raise ValueError("baseline build-frozen input binding is incomplete")
    if SHA256.fullmatch(str(row.get("input_fingerprint_sha256", ""))) is None:
        raise ValueError("baseline official panel fingerprint is missing")
    validate_numeric_runtime(report)
    return runtime.baseline_binding(report, measurement_sha256)


def validate_rows(report: dict, spec: dict, *, statistics: bool,
                  fixed_baseline: dict | None = None) -> dict[str, float]:
    live = report["live_ladder"]
    fixed = runtime.fixed_baseline_mode(spec)
    if live.get("score_authority") != runtime.score_authority(spec):
        raise ValueError("signed scores cannot substitute for actual reruns")
    rows = live["references"]
    if set(rows) != set(runtime.reference_rungs(spec)):
        raise ValueError("the declared live reference arms are required")
    if fixed and (not fixed_baseline or report.get("fixed_baseline") != fixed_baseline):
        raise ValueError("formal/audit fixed baseline differs from its release measurement")
    expected_cases = int(spec["held_out"]["cases"] if statistics
                         else spec["held_out"]["release_count"])
    # The current statistics protocol declares 80 public diagnostics in its
    # bound evaluator. A future count belongs in the bound held_out contract.
    public_cases = spec["held_out"].get("public_cases", 80) if statistics else 0
    if statistics and (type(public_cases) is not int or public_cases <= 0):
        raise ValueError("invalid protocol public case count")
    candidate = report["candidate_summary"]
    if not candidate.get("complete") or candidate.get("cases") != expected_cases:
        raise ValueError("formal control candidate did not complete the declared panel")
    candidate_metric = candidate.get("metric")
    if (not isinstance(candidate_metric, (int, float)) or isinstance(candidate_metric, bool)
            or not math.isfinite(candidate_metric) or not 0 <= candidate_metric <= 1):
        raise ValueError("formal control candidate has an invalid score")
    if statistics:
        if (candidate.get("public_cases") != public_cases
                or candidate.get("validity") != 1
                or candidate.get("strict_validity") != 1
                or candidate.get("failure_mode") != "pass"):
            raise ValueError("formal control candidate did not pass the full statistical protocol")
    elif candidate.get("failed_cases") != 0:
        raise ValueError("formal control candidate contains failed mathematical cases")
    if not 0 < float(candidate.get("wall_sec", 0)) <= float(spec["time_limit_sec"]):
        raise ValueError("formal control candidate exceeded its evaluator budget")
    runtime.check_inputs(candidate, live)
    masks = [live["candidate_resources"]["cpu_affinity"]]
    allocations = [live["candidate_resources"]]
    scores = {"baseline": float(fixed_baseline["value"])} if fixed else {}
    for name, row in rows.items():
        score = row.get("metric")
        if (not isinstance(score, (int, float)) or isinstance(score, bool)
                or not math.isfinite(score) or not 0 <= score <= 1):
            raise ValueError(f"invalid {name} score")
        screened_starter = (name == "baseline" and not row.get("complete")
                            and row.get("failure_mode") == "F3_degenerate"
                            and row.get("execution_ok") and score == 0)
        if not screened_starter:
            if not row.get("complete") or row.get("cases") != expected_cases:
                raise ValueError(f"{name} did not complete its full panel")
            if statistics and row.get("public_cases") != public_cases:
                raise ValueError(f"{name} omitted public evaluation")
        if not statistics and row.get("failed_cases") != 0:
            raise ValueError(f"{name} contains failed mathematical cases")
        if row.get("validity") != 1 or (statistics and row.get("strict_validity") != 1):
            raise ValueError(f"{name} did not pass strict validity")
        if statistics and name != "baseline" and row.get("failure_mode") != "pass":
            raise ValueError(f"{name} did not pass its statistical quality gates")
        if not 0 < float(row.get("wall_sec", 0)) <= float(spec["time_limit_sec"]):
            raise ValueError(f"{name} exceeded its evaluator budget")
        mask = row["resources"]["cpu_affinity"]
        masks.append(mask)
        allocations.append(row["resources"])
        scores[name] = float(score)
    count = int(spec["rerun"]["cpus_per_arm"])
    if any(item.get("affinity_enforcement") != "seccomp_deny_sched_setaffinity"
           for item in allocations):
        raise ValueError("candidate and references require enforced CPU affinity")
    arm_count = len(runtime.reference_rungs(spec)) + 1
    if any(len(mask) != count for mask in masks) or len(set().union(*map(set, masks))) != count * arm_count:
        raise ValueError("candidate and reference CPU allocations overlap")
    tie = float(spec["tie_tolerance"])
    ordered = [scores[name] for name in runtime.REFERENCES] + [float(spec["horizon"]["value"])]
    if any(right - left <= tie for left, right in zip(ordered, ordered[1:])):
        raise ValueError("measured baseline/L1/L2/L3/horizon are not strictly ordered")
    if abs(float(candidate_metric) - scores["L2"]) > tie / 2:
        raise ValueError("identical L2 candidate/reference control diverged")
    if not 0 < float(report.get("wall_sec", 0)) <= 5400:
        raise ValueError("full rerun exceeded the 90-minute final deadline")
    return scores


def validate_report(report: dict, task: Path, spec: dict, sources: dict, protocol: dict,
                    *, independent: bool, fixed_baseline: dict | None = None) -> dict[str, float]:
    fixed = runtime.fixed_baseline_mode(spec)
    if fixed:
        expected_protocol = ("published_image_independent_panel_three_live_references" if independent
                             else "published_image_candidate_and_three_live_references")
    else:
        expected_protocol = ("published_image_independent_panel_live_references" if independent
                             else "published_image_candidate_and_live_references")
    if (report.get("evidence_schema_version") != (2 if fixed else 1) or report.get("complete") is not True
            or report.get("status") != "complete" or report.get("process_exit_code") != 0
            or report.get("execution_protocol") != expected_protocol
            or IMAGE.fullmatch(str(report.get("image_digest", ""))) is None
            or report.get("sources") != sources or report.get("protocol") != protocol
            or report.get("candidate_sha256") != sources["L2"]):
        raise ValueError("formal evidence is incomplete or its source/protocol binding is stale")
    if independent and SHA256.fullmatch(str(report.get("independent_panel_fingerprint", ""))) is None:
        raise ValueError("independent audit panel identity is missing")
    inputs = report.get("runtime_inputs")
    expected_files = {"private/evaluation_instances.json"} if (task / "tests/fixed_suite.py").exists() else set()
    if (not isinstance(inputs, dict) or set(inputs) != expected_files
            or any(SHA256.fullmatch(str(value)) is None for value in inputs.values())):
        raise ValueError("build-frozen input binding is incomplete")
    validate_numeric_runtime(report)
    statistics = (task / "tests" / "metrics.py").exists()
    if fixed and not independent:
        baseline = fixed_baseline or {}
        if report.get("runtime_inputs") != baseline.get("runtime_inputs"):
            raise ValueError("formal and fixed baseline build inputs differ")
        summary = baseline.get("evaluation", {})
        if summary.get("complete"):
            for key in ("input_fingerprint_sha256", "public_input_fingerprint_sha256"):
                if report["candidate_summary"].get(key) != summary.get(key):
                    raise ValueError("formal and fixed baseline official panels differ")
    return validate_rows(report, spec, statistics=statistics, fixed_baseline=fixed_baseline)


def sign(task: Path, formal_path: Path, audit_paths: list[Path], *,
         audit_plan: Path | None = None, evidence_prefix: str = "rerun",
         baseline_path: Path | None = None) -> dict:
    plan_path = audit_plan or task / "solution" / "rerun_audit_plan_v1.json"
    if audit_plan is None and not plan_path.is_file():
        raise ValueError("no default audit plan; pass --audit-plan with the preregistered plan")
    tests = task / "tests"
    spec = read_json(tests / "ladder" / "spec.json")
    if spec.get("ladder_mode") != "rerun":
        raise ValueError("this signer supports live CPU ladders")
    environment = tomllib.loads((task / "task.toml").read_text())["environment"]
    fixed = runtime.fixed_baseline_mode(spec)
    if fixed and spec["rerun"].get("score_authority") != runtime.FIXED_SCORE_AUTHORITY:
        raise ValueError("fixed-baseline score authority is not configured")
    arm_count = len(runtime.reference_rungs(spec)) + 1
    if int(environment["cpus"]) < arm_count * int(spec["rerun"]["cpus_per_arm"]):
        raise ValueError("task resources cannot execute all declared live arms")
    if fixed and (environment["cpus"] != 16 or environment["memory_mb"] != 65536):
        raise ValueError("fixed-baseline release requires 16 CPUs and 65536 MB")
    validate_provenance(task)
    sources = source_hashes(task)
    protocol = runtime.protocol_binding(tests, spec)
    baseline = None
    baseline_report = None
    baseline_bytes = None
    if fixed:
        if baseline_path is None:
            raise ValueError("fixed-baseline release requires its measured baseline report")
        baseline_bytes = baseline_path.read_bytes()
        baseline_report = json.loads(baseline_bytes)
        baseline = validate_baseline_report(baseline_report, task, spec, sources, protocol,
                                            hashlib.sha256(baseline_bytes).hexdigest())
        if baseline["calibration_image"] != environment["docker_image"]:
            raise ValueError("baseline image differs from the pinned calibration image")
    formal = read_json(formal_path)
    scores = validate_report(formal, task, spec, sources, protocol, independent=False,
                             fixed_baseline=baseline)
    if formal["image_digest"] != environment["docker_image"]:
        raise ValueError("formal image is not the currently pinned calibration image")
    if len(audit_paths) != AUDIT_COUNT:
        raise ValueError(f"exactly {AUDIT_COUNT} independent full audit roots are required")
    audits = [read_json(path) for path in audit_paths]
    fingerprints = [audit.get("independent_panel_fingerprint") for audit in audits]
    if re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,95}", evidence_prefix) is None:
        raise ValueError("invalid evidence prefix")
    receipt_file = runtime.release_receipt_path(spec)
    plan = read_json(plan_path)
    if (plan.get("sources") != sources or plan.get("protocol_sha256") != protocol["sha256"]
            or plan.get("calibration_image") != formal["image_digest"]
            or plan.get("root_fingerprints") != fingerprints):
        raise ValueError("independent audits do not match the frozen source/panel plan")
    if len(set(fingerprints)) != AUDIT_COUNT:
        raise ValueError("audit roots are repeated")
    for audit in audits:
        validate_report(audit, task, spec, sources, protocol, independent=True,
                         fixed_baseline=baseline)
        if audit["image_digest"] != formal["image_digest"]:
            raise ValueError("formal and audit images differ")
        if audit.get("driver_sha256") != plan.get("driver_sha256"):
            raise ValueError("independent audit driver changed after preregistration")
        if audit["candidate_summary"]["input_fingerprint_sha256"] == formal["candidate_summary"]["input_fingerprint_sha256"]:
            raise ValueError("an audit reused the official final panel")
    evidence = {}
    reports = [("formal", formal), *[(f"audit_{index}", report)
                                     for index, report in enumerate(audits, 1)], ("plan", plan)]
    if fixed:
        reports.insert(0, ("baseline", baseline_report))
    for label, report in reports:
        relative = f"ladder/artifacts/{evidence_prefix}-{label}-v1.json"
        if (tests / relative).exists() and read_json(tests / relative) != report:
            raise ValueError("evidence identity already contains another report; use a new prefix")
        if label == "baseline":
            if (tests / relative).exists() and runtime.sha256(tests / relative) != baseline["measurement_sha256"]:
                raise ValueError("baseline evidence identity has different bytes; use a new prefix")
            atomic_bytes(tests / relative, baseline_bytes)
        else:
            atomic_json(tests / relative, report)
        evidence[label] = {"file": relative, "sha256": runtime.sha256(tests / relative)}
    receipt = {
        "schema_version": 4 if fixed else 3, "task": task.name, "metric": spec["metric"],
        "ladder_mode": "rerun", "score_authority": runtime.score_authority(spec),
        "calibration_image": formal["image_digest"], "sources": sources,
        "protocol_sha256": protocol["sha256"], "runtime_inputs": formal["runtime_inputs"],
        "audit_scores": scores, "evidence": evidence,
        "audit_root_count": AUDIT_COUNT,
        "signing_policy": "full_fixed_panel_and_five_independent_full_roots_v1",
    }
    if fixed:
        receipt["fixed_baseline"] = baseline
    if (tests / receipt_file).exists() and read_json(tests / receipt_file) != receipt:
        raise ValueError("signature identity already exists; configure a new signature_file")
    atomic_json(tests / receipt_file, receipt)
    digest = runtime.sha256(tests / receipt_file)
    for rung in runtime.RUNGS:
        canonical = tests / "ladder" / rung.lower() / "meta.yaml"
        metadata = load_metadata(canonical)
        metadata["method"]["provenance"]["artifact_sha256"] = sources[rung]
        metadata["score"].update(
            value=scores[rung], signature_sha256=digest, source_sha256=sources[rung], eligible=True,
        )
        metadata["attributes"].update(
            status="released", authority="audit_only", signature_file=receipt_file,
            image_digest=formal["image_digest"],
        )
        metadata["reference"]["source_definition"] = f"Source binding from source_hashes() in infra/sign_rerun_ladder.py, recorded in {receipt_file} sources.{rung}."
        metadata["evidence"]["signature_definition"] = f"SHA256 of the exact {receipt_file} receipt bytes."
        metadata["evidence"]["records"].append(f"sha256:{digest}:tests/{receipt_file}")
        metadata["evidence"]["runs"] = {"count": AUDIT_COUNT, "unit": "independent complete official-panel audit roots"}
        validate_metadata(metadata, rung=rung, mode="rerun")
        write_metadata(canonical, metadata)
    spec["rerun"]["signature_sha256"] = digest
    if fixed:
        spec["baseline"] = {
            "value": scores["baseline"], "source": "release_calibration", "authority": "signed_release",
            "source_sha256": sources["baseline"], "measurement_sha256": baseline["measurement_sha256"],
            "signature_file": receipt_file, "signature_sha256": digest,
        }
    else:
        spec["baseline"] = {"value": scores["baseline"], "source": "live_starter_rerun", "authority": "audit_only"}
    spec["release_evidence"] = evidence
    spec.update(release_blocked=False, release_ready=True, release_blocker="",
                release_note=("Signed source/protocol provenance passed a complete final panel and five independent full audits; "
                              + ("final scores use the measured fixed baseline and live L1/L2/L3." if fixed
                                 else "final scores use live reruns.")))
    if "test_oracle" in spec:
        spec["test_oracle"] = {"note": "Candidate loop-test runs the full evaluator. Final L1/L2/L3 scores come from live reruns."}
    atomic_json(tests / "ladder" / "spec.json", spec)
    # Locally generated build-only inputs may be absent, so the immutable final
    # image performs the complete runtime-input binding check after publication.
    if runtime.runtime_input_binding(tests) == formal["runtime_inputs"]:
        runtime.load_release(tests, spec, sources)
    return {"task": task.name, "receipt_sha256": digest, "scores": scores,
            "calibration_image": formal["image_digest"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("--formal-report", type=Path, required=True)
    parser.add_argument("--baseline-report", type=Path)
    parser.add_argument("--audit-report", type=Path, action="append", required=True)
    parser.add_argument("--audit-plan", type=Path)
    parser.add_argument("--evidence-prefix", default="rerun")
    arguments = parser.parse_args()
    print(json.dumps(sign(arguments.task.resolve(), arguments.formal_report,
                          arguments.audit_report, audit_plan=arguments.audit_plan,
                          evidence_prefix=arguments.evidence_prefix,
                          baseline_path=arguments.baseline_report), indent=2))


if __name__ == "__main__":
    main()
