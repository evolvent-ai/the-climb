#!/usr/bin/env python3
"""Evaluate fresh processes in serial blocks of one LP and accuracy target."""

from __future__ import annotations

from scientific_domains import scientific_domain
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time

from evaluator import evaluate_attempt
from lp_protocol import INPUT_MAGIC, OUTPUT_MAGIC
from lp_cases import case_algorithm_seed, fresh_lp as _fresh_lp, real_lp as _real_lp
from scoring import TARGETS, aggregate_instances, benchmark_statistics, instance_score, target_scores


SCHEDULE = "serial_case_target_method_v1"
EVALUATION_WALL_SECONDS = 5400
VERIFIER_WALL_SECONDS = 7200
MAX_TARGET_CAP_SUM_SECONDS = 1200


@dataclass(frozen=True)
class EvaluationMethod:
    name: str
    binary: Path
    runtime_dir: Path
    progress_path: Path | None
    input_magic: bytes = INPUT_MAGIC
    output_magic: bytes = OUTPUT_MAGIC


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_suite_budget(suite: dict) -> None:
    """Reserve 40 minutes beyond four full solver budgets for verifier overhead."""
    caps = [float(case["target_cap_seconds"])
            for track in ("fresh", "real") for case in suite[track]]
    if any(not math.isfinite(cap) or cap <= 0 for cap in caps):
        raise ValueError("every target cap must be finite and positive")
    if sum(caps) * len(TARGETS) > MAX_TARGET_CAP_SUM_SECONDS:
        raise ValueError("complete panel exceeds its 20-minute solver budget")


def prepare_runtime(
    binary: Path, *, candidate_exec_path: Path, runtime_dir: Path, venv_dir: Path,
    input_magic: bytes = INPUT_MAGIC, output_magic: bytes = OUTPUT_MAGIC,
) -> dict:
    """Load public runtime pages once and retain the bounded setup cost."""
    instance, fingerprint = _fresh_lp({
        "seed_hex": f"{140018:032x}", "profile": "block_angular",
        "rows": 32, "columns": 48, "target_nnz": 220,
    })
    attempt = evaluate_attempt(
        binary, instance, target=1e-8, wall_cap_seconds=90, algorithm_seed=749,
        candidate_exec_path=candidate_exec_path, runtime_dir=runtime_dir,
        venv_dir=venv_dir, input_magic=input_magic, output_magic=output_magic,
    )
    return {"instance_sha256": fingerprint, "attempt": attempt.to_dict()}


def evaluate_methods(
    methods: tuple[EvaluationMethod, ...],
    suite_path: Path,
    *,
    candidate_exec_path: Path,
    venv_dir: Path,
    schedule_path: Path | None,
) -> dict[str, dict]:
    """Run each method once per target before moving to the next target.

    Each method's wall_seconds is its measured active work, including the shared
    materialization cost. It excludes time spent executing other methods. The
    separate schedule records actual elapsed time for the whole serial run.
    """
    if not methods or len({method.name for method in methods}) != len(methods):
        raise ValueError("evaluation requires distinct method names")
    for method in methods:
        method.binary.resolve(strict=True)
    suite_path = suite_path.resolve(strict=True)
    suite = json.loads(suite_path.read_text())
    if suite.get("schema_version") != 1:
        raise ValueError("unsupported private-suite schema")
    if type(suite.get("timing_repetitions", 1)) is not int or suite.get("timing_repetitions", 1) != 1:
        raise ValueError("target-block evaluation requires one process per target")
    for track in ("fresh", "real"):
        if not isinstance(suite.get(track), list) or not suite[track]:
            raise ValueError(f"private suite has no {track}-track cases")
    validate_suite_budget(suite)
    started = time.monotonic()
    schedule = {"execution": SCHEDULE, "complete": False,
                "method_order": [method.name for method in methods], "attempts": []}
    reports = {
        method.name: {
            "schema_version": 1,
            "execution_protocol": "offline_candidate_exec_fresh_process_per_target",
            "evaluation_schedule": SCHEDULE,
            "suite_sha256": _sha256(suite_path),
            "candidate_binary_sha256": _sha256(method.binary),
            "expected_case_count": len(suite["fresh"]) + len(suite["real"]),
            "timing_repetitions": 1,
            "wall_time_basis": "active_work_including_shared_materialization",
            "wall_seconds": 0.0,
            "case_count": 0,
            "complete": False,
            "records": [],
        }
        for method in methods
    }

    def checkpoint() -> None:
        for method in methods:
            if method.progress_path is not None:
                _write(method.progress_path, reports[method.name])
        if schedule_path is not None:
            schedule["wall_seconds"] = time.monotonic() - started
            _write(schedule_path, schedule)

    checkpoint()
    for method in methods:
        preparation_started = time.monotonic()
        report = reports[method.name]
        report["non_scored_public_warmup"] = prepare_runtime(
            method.binary, candidate_exec_path=candidate_exec_path,
            runtime_dir=method.runtime_dir, venv_dir=venv_dir,
            input_magic=method.input_magic, output_magic=method.output_magic,
        )
        report["wall_seconds"] += time.monotonic() - preparation_started
        checkpoint()
    for track, loader in (("fresh", _fresh_lp), ("real", _real_lp)):
        for specification in suite[track]:
            materialization_started = time.monotonic()
            load_spec = specification
            if (
                track == "real"
                and suite.get("split") == "private_release"
                and "objective_perturbation_seed" not in specification
            ):
                derived_seed = int.from_bytes(
                    hashlib.blake2b(
                        f"{specification['ordinal']}:{specification['case_sha256']}".encode("ascii"),
                        key=int(suite["algorithm_seed_base"]).to_bytes(8, "big"),
                        digest_size=8,
                        person=b"obj-perturb",
                    ).digest(),
                    "big",
                ) % (2**63)
                load_spec = {
                    **specification,
                    "objective_perturbation_seed": derived_seed,
                    "objective_perturbation_scale": 0.03,
                }
            instance, fingerprint = loader(load_spec)
            materialization_seconds = time.monotonic() - materialization_started
            base_seed = case_algorithm_seed(suite["algorithm_seed_base"], fingerprint)
            for report in reports.values():
                report["wall_seconds"] += materialization_seconds
                report["in_progress_case"] = {
                    "track": track, "profile": specification["profile"],
                    "instance_sha256": fingerprint, "attempts": [],
                }
            for target in TARGETS:
                seed = int.from_bytes(hashlib.blake2b(
                    f"{base_seed}:{target:.0e}".encode(), digest_size=8,
                    person=scientific_domain("target_seed"),
                ).digest(), "big")
                for method in methods:
                    report = reports[method.name]
                    attempt_started = time.monotonic()
                    attempt = evaluate_attempt(
                        method.binary, instance, target=target,
                        wall_cap_seconds=specification["target_cap_seconds"],
                        algorithm_seed=seed, candidate_exec_path=candidate_exec_path,
                        runtime_dir=method.runtime_dir, venv_dir=venv_dir,
                        input_magic=method.input_magic, output_magic=method.output_magic,
                    ).to_dict()
                    attempt_finished = time.monotonic()
                    report["wall_seconds"] += attempt_finished - attempt_started
                    report["in_progress_case"]["attempts"].append(attempt)
                    schedule["attempts"].append({
                        "case_index": report["case_count"], "target": target,
                        "method": method.name,
                        "started_elapsed_seconds": attempt_started - started,
                        "finished_elapsed_seconds": attempt_finished - started,
                    })
                    checkpoint()
            for report in reports.values():
                record = report.pop("in_progress_case")
                scores = target_scores(record["attempts"])
                record.update(attempt_scores={str(k): v for k, v in scores.items()},
                              score=instance_score(scores))
                report["records"].append(record)
                report["case_count"] += 1
            checkpoint()
    for report in reports.values():
        report.update(complete=True, aggregate=aggregate_instances(report["records"]),
                      benchmark_statistics=benchmark_statistics(report["records"]))
    schedule["complete"] = True
    checkpoint()
    return reports


def evaluate_suite(
    binary: Path,
    suite_path: Path,
    *,
    candidate_exec_path: Path,
    runtime_dir: Path,
    venv_dir: Path,
    progress_path: Path | None = None,
) -> dict:
    """Use the identical target-block path for a single-method loop-test."""
    method = EvaluationMethod("candidate", binary, runtime_dir, progress_path)
    reports = evaluate_methods(
        (method,), suite_path, candidate_exec_path=candidate_exec_path, venv_dir=venv_dir,
        schedule_path=None,
    )
    return reports[method.name]


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-exec", type=Path,
                        default=Path(os.environ.get("TASK_INFRA_DIR", "/opt/task_infra")) / "candidate_exec.py")
    parser.add_argument("--runtime-dir", type=Path, default=Path("/opt/task-runtime/artifact"))
    parser.add_argument("--venv-dir", type=Path, default=Path("/opt/task-runtime/venv"))
    args = parser.parse_args()
    report = evaluate_suite(args.binary, args.suite, candidate_exec_path=args.candidate_exec,
                            runtime_dir=args.runtime_dir, venv_dir=args.venv_dir,
                            progress_path=args.output.with_suffix(".progress.json"))
    _write(args.output, report)


if __name__ == "__main__":
    main()
