"""Validate calibration artifacts and recompute every reference metric."""

from __future__ import annotations

from scientific_domains import scientific_domain
import hashlib
import json
import math
import os
import stat
import statistics
import tarfile
from pathlib import Path, PurePosixPath

import sys

sys.path.insert(0, "/opt/task_infra")
try:
    from metadata import load_metadata, validate_metadata
except ModuleNotFoundError:
    from climb_bench.metadata import load_metadata, validate_metadata

from lp_cases import case_algorithm_seed, case_source_path
from scoring import TARGETS, aggregate_instances, attempt_score, benchmark_statistics, instance_score, target_scores


RUNGS = ("baseline", "L1", "L2", "L3")
CERTIFICATE_FLOOR = {"kind": "no_certified_targets", "value": 0.0}
MAX_ARCHIVE_BYTES = 32 * 1024 * 1024


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def protocol_files(tests: Path, tools: Path, build_inputs: Path,
                   infra: Path = Path("/opt/task_infra")) -> dict[str, str]:
    """Bind grader, numerical tools, build recipe and the shared namespace boundary."""
    files = {}
    for base, prefix, paths in (
        (tests, "grader", [p for p in tests.glob("*.py") if not p.name.startswith("test_")]
         + list((tests / "pipeline").glob("*.py")) + [tests / "test.sh"]),
        (tools, "tools", list(tools.glob("*.py"))),
        (build_inputs, "build", [build_inputs / "build_candidate.py", build_inputs / "task_candidate_adapter.c"]),
        (infra, "infra", list(infra.glob("*.py")) + list(infra.glob("*.sh"))),
    ):
        if not paths:
            raise ValueError(f"missing trusted protocol files: {prefix}")
        for path in sorted(paths):
            if path.is_symlink() or not path.is_file():
                raise ValueError("protocol binding requires regular trusted files")
            files[f"{prefix}/{path.relative_to(base).as_posix()}"] = sha256(path)
    return files



def reference_binding(tests: Path, spec: dict, tools: Path, build_inputs: Path, infra: Path) -> dict:
    current = protocol_files(tests, tools, build_inputs, infra)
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
    if binding.get("schema_version") != 1 or binding.get("current_protocol_files") != current:
        raise ValueError("current implementation differs from its installation binding")
    if binding.get("current_spec") != {
        key: value for key, value in spec.items() if key != "historical_installation_binding"
    }:
        raise ValueError("current ladder contract differs from its installation binding")
    for name, expected in binding["installed_reference_files"].items():
        path = Path(name)
        if path.is_symlink() or not path.is_file() or sha256(path) != expected:
            raise ValueError("original selected reference runtime differs")
    for name, target in binding["protected_aliases"].items():
        if not Path(name).is_symlink() or os.readlink(name) != target:
            raise ValueError("protected original runtime alias differs")
    encode = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return {"historical_protocol_files": binding["historical_protocol_files"],
            "historical_protocol_sha256": encode(binding["historical_protocol_files"]),
            "current_protocol_sha256": encode(current)}

def bound_file(root: Path, binding: dict[str, str]) -> Path:
    """Resolve a content-bound regular artifact within a trusted bundle."""
    relative = PurePosixPath(binding["file"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("measurement path escapes the immutable reference bundle")
    path = root
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("reference artifact path contains a symlink")
    if not path.is_file() or sha256(path) != binding["sha256"]:
        raise ValueError("reference artifact digest mismatch")
    return path


def archive_tree_sha256(path: Path) -> str:
    """Hash the exact regular source bytes in a snapshot without extracting it."""
    payloads: dict[str, bytes] = {}
    total = 0
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            relative = PurePosixPath(member.name)
            if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != "source":
                raise ValueError("invalid source archive path")
            if member.isdir():
                continue
            if not member.isfile() or len(relative.parts) < 2:
                raise ValueError("source archive contains a link or special file")
            name = PurePosixPath(*relative.parts[1:]).as_posix()
            total += member.size
            if name in payloads or total > MAX_ARCHIVE_BYTES:
                raise ValueError("source archive is duplicate or too large")
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError("source archive member is unreadable")
            payloads[name] = stream.read()
    if not payloads:
        raise ValueError("source archive is empty")
    digest = hashlib.sha256()
    for name, payload in sorted(payloads.items()):
        encoded = name.encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "big"))
        digest.update(encoded)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _nonnegative(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError(f"{label} must be numeric")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be finite and nonnegative")
    return float(value)


def _same_numbers(actual: object, expected: object) -> bool:
    """Allow roundoff when older Python reports are checked by newer libm/sum."""
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and actual.keys() == expected.keys()
                and all(_same_numbers(actual[key], value) for key, value in expected.items()))
    if isinstance(expected, float):
        return (type(actual) in (int, float)
                and math.isclose(actual, expected, rel_tol=2e-14, abs_tol=2e-15))
    return actual == expected


def _validate_attempt(attempt: dict, target: float, cap: float, seed: int, repetition: int = 0) -> None:
    if (attempt["target"] != target or attempt["wall_cap_seconds"] != cap
            or attempt["algorithm_seed"] != seed
            or type(attempt.get("repetition", 0)) is not int
            or attempt.get("repetition", 0) != repetition):
        raise ValueError("measurement target, cap, algorithm seed or repetition differs")
    elapsed = _nonnegative(attempt["elapsed_seconds"], "attempt time")
    status = attempt["run_status"]
    if status not in {"ok", "timeout", "runtime_error", "invalid_output"}:
        raise ValueError("unknown attempt outcome")
    kkt = attempt["kkt"]
    passed = False
    if kkt is not None:
        if status != "ok" or attempt["returncode"] != 0:
            raise ValueError("failed process has a certificate")
        residuals = [kkt[key] for key in ("rho_primal", "rho_dual", "rho_gap")]
        # JSON null represents a nonfinite residual from a failed certificate.
        error = None if any(value is None for value in residuals) else max(
            _nonnegative(value, "KKT residual") for value in residuals)
        if error != kkt["error"]:
            raise ValueError("KKT maximum is inconsistent")
        if kkt["rho_stationarity"] is not None and kkt["rho_dual"] is not None:
            if _nonnegative(kkt["rho_stationarity"], "stationarity") > kkt["rho_dual"]:
                raise ValueError("stationarity exceeds the recorded dual residual")
        passed = error is not None and error <= target
        if passed:
            primal, dual = kkt["primal_objective"], kkt["dual_objective"]
            if not all(isinstance(v, (float, int)) and math.isfinite(v) for v in (primal, dual)):
                raise ValueError("passing certificate has nonfinite objectives")
            gap = abs(primal - dual) / (1.0 + abs(primal) + abs(dual))
            if not math.isclose(gap, kkt["rho_gap"], rel_tol=1e-12, abs_tol=1e-16):
                raise ValueError("certificate gap differs from recorded objectives")
    if attempt["certificate_passed"] is not passed:
        raise ValueError("certificate flag is inconsistent with the independent KKT record")
    expected = attempt_score(elapsed, cap, certificate_passed=passed)
    if not _same_numbers(attempt["score"], expected):
        raise ValueError("attempt score differs from measured time and certificate")


def validate_report(report: dict, suite: dict, panel: list[dict]) -> float:
    """Check a full report against the actual candidate's cases and recompute its score.

    The caller supplies the case records from the current trusted evaluation.
    This checks materialized LP fingerprints as well as the frozen suite bytes;
    a complete report from a different set of instances cannot serve as an anchor.
    """
    specifications = [(track, case) for track in ("fresh", "real") for case in suite[track]]
    repetitions = suite.get("timing_repetitions", 1)
    if type(repetitions) is not int or repetitions not in (1, 2):
        raise ValueError("invalid registered timing repetition count")
    if (report.get("complete") is not True or report.get("schema_version") != 1
            or report.get("execution_protocol") != "offline_candidate_exec_fresh_process_per_target"
            or report.get("case_count") != len(specifications)
            or report.get("expected_case_count") != len(specifications)
            or type(report.get("timing_repetitions", 1)) is not int
            or report.get("timing_repetitions", 1) != repetitions
            or len(report["records"]) != len(specifications) or len(panel) != len(specifications)):
        raise ValueError("reference measurement does not contain the complete panel")
    elapsed_total = 0.0
    fingerprints = []
    for record, current, (track, case) in zip(report["records"], panel, specifications, strict=True):
        fingerprint = current["instance_sha256"]
        if (record["track"] != track or record["profile"] != case["profile"]
                or record["instance_sha256"] != fingerprint):
            raise ValueError("reference case differs from the actual candidate panel")
        fingerprints.append(fingerprint)
        attempts = record["attempts"]
        if len(attempts) != len(TARGETS) * repetitions:
            raise ValueError("missing or duplicate accuracy target repetition")
        base_seed = case_algorithm_seed(suite["algorithm_seed_base"], fingerprint)
        target_repetitions = [(target, repetition) for target in TARGETS for repetition in range(repetitions)]
        for attempt, (target, repetition) in zip(attempts, target_repetitions, strict=True):
            seed = int.from_bytes(hashlib.blake2b(
                f"{base_seed}:{target:.0e}".encode(), digest_size=8,
                person=scientific_domain("target_seed")).digest(), "big")
            _validate_attempt(attempt, target, case["target_cap_seconds"], seed, repetition)
            elapsed_total += attempt["elapsed_seconds"]
        scores = {str(target): score for target, score in target_scores(attempts).items()}
        if (not _same_numbers(record["attempt_scores"], scores)
                or not _same_numbers(record["score"], instance_score(scores))):
            raise ValueError("case score differs from the full target records")
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError("reference panel contains duplicate LPs")
    warmup = report["non_scored_public_warmup"]
    _validate_attempt(warmup["attempt"], 1e-8, 90.0, 749)
    elapsed_total += warmup["attempt"]["elapsed_seconds"]
    wall = _nonnegative(report["wall_seconds"], "evaluation time")
    full_wall = _nonnegative(report["full_wall_seconds"], "complete evaluation time")
    if wall + .01 < elapsed_total or full_wall + .01 < wall or full_wall > 5400:
        raise ValueError("measurement wall time is inconsistent or exceeds the verifier budget")
    if not _same_numbers(report["aggregate"], aggregate_instances(report["records"])):
        raise ValueError("aggregate differs from recomputed reference measurements")
    if not _same_numbers(report["benchmark_statistics"], benchmark_statistics(report["records"])):
        raise ValueError("benchmark table differs from recomputed reference measurements")
    return float(report["aggregate"]["overall"])


def read_calibration(tests: Path, spec: dict) -> dict:
    """Read the immutable declaration before preparing its reference sources."""
    if spec.get("release_blocked", True) or spec.get("mode_decision_pending", True):
        raise ValueError("scientific release calibration is incomplete")
    declaration = spec["calibration"]
    bundle = tests / "ladder"
    receipt = json.loads(bound_file(bundle, declaration).read_text())
    if (receipt["schema_version"], receipt["ladder_mode"]) not in {
            (2, "precomputed"), (3, "rerun"), (4, "rerun"), (5, "rerun"), (6, "rerun"),
            (7, "precomputed"), (8, "rerun")}:
        raise ValueError("unsupported calibration contract")
    if receipt["ladder_mode"] != spec["ladder_mode"]:
        raise ValueError("reference mode differs")
    if receipt["schema_version"] in (5, 6, 7, 8):
        if (receipt.get("floor") != CERTIFICATE_FLOOR or spec.get("floor") != CERTIFICATE_FLOOR
                or type(receipt["scores"]["baseline"]) is not float
                or receipt["scores"]["baseline"] != 0.0
                or set(receipt["reference_sources"]) != set(RUNGS[1:])
                or set(receipt["measurements"]) != set(RUNGS[1:])):
            raise ValueError("certificate floor must be exactly zero with three measured semantic references")
    if receipt["ladder_mode"] == "rerun":
        live_rungs = list(RUNGS if receipt["schema_version"] == 4 else RUNGS[1:])
        if (receipt.get("rerun_rungs", list(RUNGS[1:])) != live_rungs
                or spec.get("rerun_rungs", list(RUNGS[1:])) != live_rungs):
            raise ValueError("live reference selection differs from its calibrated schema")
    if receipt["schema_version"] == 8:
        if (receipt.get("targets") != list(TARGETS) or spec.get("targets") != list(TARGETS)
                or receipt.get("metric") != spec.get("metric")):
            raise ValueError("formal metric or accuracy target differs from calibration")
    if receipt["schema_version"] in (6, 7, 8):
        from pipeline.step_2_evaluate import SCHEDULE
        if receipt.get("evaluation_schedule") != SCHEDULE or spec.get("evaluation_schedule") != SCHEDULE:
            raise ValueError("reference execution schedule differs")
    return receipt


def load_receipt(tests: Path, spec: dict, evaluation: dict, *,
                 tools: Path = Path("/opt/task-tools"),
                 build_inputs: Path = Path("/opt/task-build-inputs"),
                 infra: Path = Path("/opt/task_infra"),
                 runtime_manifest: Path = Path("/opt/task-runtime/runtime_manifest.json")) -> dict:
    """Validate calibration against the actual completed candidate evaluation."""
    receipt = read_calibration(tests, spec)
    declaration = spec["calibration"]
    bundle = tests / "ladder"
    identity = reference_binding(tests, spec, tools, build_inputs, infra)
    protocol = identity["historical_protocol_files"]
    if receipt["protocol_files"] != protocol:
        raise ValueError("evaluation implementation changed since reference measurement")
    suite_path = tests / "private/evaluation_suite_v3.json"
    suite_sha = sha256(suite_path)
    if receipt["suite_sha256"] != suite_sha or evaluation["suite_sha256"] != suite_sha:
        raise ValueError("reference and candidate panels differ")
    suite = json.loads(suite_path.read_text())
    data_files = {case["case_path"]: sha256(case_source_path(case, private_root=tests / "private"))
                  for case in suite["real"]}
    if receipt["data_files"] != data_files or any(
            data_files[case["case_path"]] != case["case_sha256"] for case in suite["real"]):
        raise ValueError("reference application data differs")
    manifest_path = bound_file(bundle, receipt["runtime_manifest"])
    runtime_sha = sha256(runtime_manifest)
    if sha256(manifest_path) != runtime_sha:
        raise ValueError("reference software runtime differs")
    if receipt["horizon"] != spec["horizon"] or receipt["tie_tolerance"] != spec["tie_tolerance"]:
        raise ValueError("reference scoring policy differs")
    validate_report(evaluation, suite, evaluation["records"])
    if receipt["schema_version"] in (6, 7, 8) and evaluation.get("evaluation_schedule") != receipt["evaluation_schedule"]:
        raise ValueError("candidate execution schedule differs from calibration")
    measured_rungs = RUNGS[1:] if receipt["schema_version"] in (5, 6, 7, 8) else RUNGS
    live_protocol_updated = (
        receipt["ladder_mode"] == "rerun"
        and identity["historical_protocol_sha256"] != identity["current_protocol_sha256"]
    )
    historical_warmup: str | None = None
    historical_panel: list[dict] | None = None
    for rung in measured_rungs:
        source = receipt["reference_sources"][rung]
        source_tree = archive_tree_sha256(bound_file(tests if receipt["schema_version"] == 8 else bundle, source))
        if source_tree != source["tree_sha256"]:
            raise ValueError("reference source tree differs from its archived bytes")
        scores, workers, gpu_ids = [], set(), set()
        for measurement in receipt["measurements"][rung]:
            report_path = bound_file(bundle, measurement["report"])
            report = json.loads(report_path.read_text())
            if receipt["schema_version"] in (6, 7, 8) and report.get("evaluation_schedule") != receipt["evaluation_schedule"]:
                raise ValueError("measurement execution schedule differs from calibration")
            worker = json.loads(bound_file(bundle, measurement["worker"]).read_text())
            archived_source = bound_file(bundle, measurement["source"])
            binary_sha = sha256(bound_file(bundle, measurement["binary"]))
            if (report["suite_sha256"] != suite_sha
                    or report["candidate_source_tree_sha256"] != source_tree
                    or report["candidate_source_archive_sha256"] != sha256(archived_source)
                    or archive_tree_sha256(archived_source) != source_tree
                    or report["candidate_binary_sha256"] != binary_sha):
                raise ValueError("reference report is not bound to its actual source and binary")
            if (worker["report_sha256"] != sha256(report_path)
                    or worker["runtime_manifest_sha256"] != runtime_sha
                    or worker["protocol_files"] != protocol
                    or worker["gpu_name"] != "NVIDIA H100 80GB HBM3"
                    or worker["cpus"] != 32 or worker["memory_mb"] != 65536
                    or not worker["gpu_uuid"] or not worker["sandbox_id"]):
                raise ValueError("reference worker evidence differs from the hardware/runtime contract")
            workers.add(worker["sandbox_id"])
            gpu_ids.add(worker["gpu_uuid"])
            if live_protocol_updated:
                warmup_sha = report["non_scored_public_warmup"]["instance_sha256"]
                if historical_warmup is None:
                    historical_warmup = warmup_sha
                    historical_panel = report["records"]
                elif warmup_sha != historical_warmup:
                    raise ValueError("reference runtime preparation differs")
                scores.append(validate_report(report, suite, historical_panel))
            else:
                if (report["non_scored_public_warmup"]["instance_sha256"]
                        != evaluation["non_scored_public_warmup"]["instance_sha256"]):
                    raise ValueError("reference runtime preparation differs")
                scores.append(validate_report(report, suite, evaluation["records"]))
        if len(scores) < 3 or len(workers) != len(scores) or len(gpu_ids) != len(scores):
            raise ValueError("reference calibration requires at least three independent workers")
        fixed = receipt["ladder_mode"] == "precomputed" or (receipt["schema_version"] == 3 and rung == "baseline")
        if fixed and (
                max(scores) - min(scores) > spec["tie_tolerance"]):
            raise ValueError("reference worker variation exceeds the ladder tie tolerance")
        score = statistics.fmean(scores)
        if not _same_numbers(score, receipt["scores"][rung]):
            raise ValueError("reference score differs from the mean of all worker measurements")
        if rung != "baseline":
            meta = load_metadata(bundle / rung.lower() / "meta.yaml")
            validate_metadata(meta, rung=rung, mode=receipt["ladder_mode"])
            signed = meta["score"]
            if (not meta["score"]["eligible"]
                    or signed["source_sha256"] != source_tree
                    or signed["signature_sha256"] != declaration["sha256"]
                    or (signed["value"] is not None if receipt["schema_version"] == 8
                        else not _same_numbers(signed["value"], score))):
                raise ValueError("reference metadata is not bound to its calibration")
    return receipt
