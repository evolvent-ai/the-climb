#!/usr/bin/env python3
"""Validate production Harbor jobs and build source-bound release evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import runpy
import sys
import tomllib
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK / "tests"))
import final_panel  # noqa: E402

TASK_NAME = "frontierstats-model-x-cit-reconstruction"
PANEL_FINGERPRINT = final_panel.EXPECTED_PANEL_FINGERPRINT_SHA256
EXPECTED_CASES = final_panel.EXPECTED_CASES
SHA256 = re.compile(r"[0-9a-f]{64}")
TASK_TEST = re.compile(
    r"(?:^|[;&|]\s*)(?:/[\w./-]+/)?loop-test(?:\s|$)", re.MULTILINE
)


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain one JSON object")
    return value


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _trial_dir(job_dir: Path) -> Path:
    trials = sorted(
        path
        for path in job_dir.iterdir()
        if path.is_dir() and (path / "result.json").is_file()
    )
    if len(trials) != 1:
        raise ValueError(f"{job_dir} must contain exactly one completed trial")
    return trials[0]


def _job_evidence_hash(job_dir: Path, trial_dir: Path) -> str:
    paths = [
        job_dir / "config.json",
        job_dir / "result.json",
        trial_dir / "config.json",
        trial_dir / "result.json",
        trial_dir / "artifacts" / "manifest.json",
        trial_dir / "artifacts" / "app" / "candidate.py",
        trial_dir / "verifier" / "reward.json",
        trial_dir / "verifier" / "reward_detail.json",
        trial_dir / "verifier" / "suite_audit_manifest.json",
    ]
    trajectory = trial_dir / "agent" / "trajectory.json"
    if trajectory.exists():
        paths.append(trajectory)
    if any(not path.is_file() for path in paths):
        missing = [str(path) for path in paths if not path.is_file()]
        raise ValueError(f"job evidence is incomplete: {missing}")
    digest = hashlib.sha256()
    for path in sorted(paths):
        label = (
            f"job/{path.relative_to(job_dir).as_posix()}"
            if path.is_relative_to(job_dir)
            else path.name
        ).encode("utf-8")
        content = path.read_bytes()
        digest.update(len(label).to_bytes(4, "big"))
        digest.update(label)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _loop_test_calls(trajectory_path: Path) -> int:
    trajectory = _read_json(trajectory_path)
    steps = trajectory.get("steps")
    if not isinstance(steps, list):
        raise ValueError("agent trajectory has no steps")
    calls = 0
    for step in steps:
        if not isinstance(step, dict):
            continue
        tool_calls = step.get("tool_calls", [])
        if not isinstance(tool_calls, list):
            continue
        for tool_call in tool_calls:
            if not isinstance(tool_call, dict):
                continue
            arguments = tool_call.get("arguments", {})
            keystrokes = arguments.get("keystrokes", "") if isinstance(arguments, dict) else ""
            if isinstance(keystrokes, str):
                calls += len(TASK_TEST.findall(keystrokes))
    return calls


def _validate_job(
    job_dir: Path,
    *,
    expected_agent: str,
    expected_model: str | None,
    image_digest: str,
    task_dir: Path,
) -> dict:
    root = _read_json(job_dir / "result.json")
    stats = root.get("stats")
    if (
        root.get("finished_at") is None
        or not isinstance(stats, dict)
        or stats.get("n_completed_trials") != 1
        or stats.get("n_errored_trials") != 0
        or stats.get("n_cancelled_trials") != 0
    ):
        raise ValueError(f"{job_dir} did not complete exactly one clean trial")
    trial_dir = _trial_dir(job_dir)
    result = _read_json(trial_dir / "result.json")
    config = _read_json(trial_dir / "config.json")
    agent = config.get("agent")
    environment = config.get("environment")
    task = config.get("task")
    if (
        result.get("exception_info") is not None
        or not isinstance(result.get("verifier_result"), dict)
        or not isinstance(agent, dict)
        or not isinstance(environment, dict)
        or environment.get("type") != "modal"
        or not isinstance(task, dict)
        or Path(str(task.get("path", ""))).resolve() != task_dir
    ):
        raise ValueError(f"{job_dir} is not a clean production Modal result")
    agent_info = result.get("agent_info")
    if not isinstance(agent_info, dict) or agent_info.get("name") != expected_agent:
        raise ValueError(f"{job_dir} used the wrong agent")
    if expected_model is None:
        if agent.get("name") != expected_agent or agent.get("model_name") is not None:
            raise ValueError(f"{job_dir} has the wrong built-in agent config")
    elif (
        agent.get("import_path") != "climb_bench.harness:JailedTerminus2"
        or agent.get("model_name") != expected_model
    ):
        raise ValueError(f"{job_dir} did not use jailed Terminus2 and the declared model")

    detail = _read_json(trial_dir / "verifier" / "reward_detail.json")
    reward = _read_json(trial_dir / "verifier" / "reward.json")
    manifest = _read_json(trial_dir / "verifier" / "suite_audit_manifest.json")
    if (
        manifest.get("panel_fingerprint_sha256") != PANEL_FINGERPRINT
        or manifest.get("cases") != EXPECTED_CASES
        or detail.get("evaluated_cases") != EXPECTED_CASES
        or reward.get("reward") != detail.get("reward")
    ):
        raise ValueError(f"{job_dir} did not use the fixed release panel")
    checksum = result.get("task_checksum")
    if not isinstance(checksum, str) or SHA256.fullmatch(checksum) is None:
        raise ValueError(f"{job_dir} has no task checksum")
    return {
        "job_dir": job_dir,
        "trial_dir": trial_dir,
        "task_checksum_sha256": checksum,
        "job_evidence_sha256": _job_evidence_hash(job_dir, trial_dir),
        "detail": detail,
        "reward": reward,
        "model": expected_model,
        "image_digest_sha256": image_digest,
    }


def _validate_agent_calibration(
    path: Path,
    *,
    digest: str,
    task_dir: Path,
    formal_report: Path | None = None,
    generator_revision_sha256: str,
    validity_reference_sha256: str,
    handout_tree_sha256: str,
    scoring_tree_sha256: str,
) -> dict:
    report = _read_json(path)
    if report.get("execution_protocol") == "retrospective_fixed_reference_v1":
        if formal_report is None or task_dir.resolve() != TASK or (
            report.get("generator_revision_sha256") != generator_revision_sha256
            or report.get("validity_reference_sha256") != validity_reference_sha256
            or report.get("handout_tree_sha256") != handout_tree_sha256
            or report.get("scoring_tree_sha256") != scoring_tree_sha256
        ):
            raise ValueError("retrospective cohort belongs to a different scientific version")
        release = runpy.run_path(str(TASK / "solution/sign_release.py"))
        release["_validate_agent_calibration"](
            report, digest, _sha256(formal_report)
        )
        return report
    if (
        report.get("schema_version") != 1
        or report.get("task") != TASK_NAME
        or report.get("decision") != "passed"
        or report.get("execution_protocol") not in {
            "production_jailed_codex_vm_fixed_panel",
            "production_jailed_external_agent_vm_fixed_panel",
            "production_modal_jailed_terminus2_fixed_panel_v1",
            "production_modal_jailed_native_fixed_panel_v1",
        }
        or report.get("image_digest_sha256") != digest
        or report.get("panel_fingerprint_sha256") != PANEL_FINGERPRINT
        or report.get("task_toml_sha256") != _sha256(task_dir / "task.toml")
        or report.get("generator_revision_sha256") != generator_revision_sha256
        or report.get("validity_reference_sha256") != validity_reference_sha256
        or report.get("handout_tree_sha256") != handout_tree_sha256
        or report.get("scoring_tree_sha256") != scoring_tree_sha256
        or SHA256.fullmatch(str(report.get("formal_report_sha256", ""))) is None
    ):
        raise ValueError("fixed-panel Codex calibration provenance is stale")
    runs = report.get("runs")
    l3_metric = float(report.get("l3_metric", float("nan")))
    tie = float(report.get("tie_tolerance", float("nan")))
    if not isinstance(runs, list) or len(runs) < 3 or not all(
        math.isfinite(value) for value in (l3_metric, tie)
    ):
        raise ValueError("fixed-panel Codex calibration is incomplete")
    models: set[str] = set()
    trials: set[str] = set()
    evidence: set[str] = set()
    for run in runs:
        metric = float(run.get("agent_metric", float("nan")))
        if (
            run.get("status") != "completed"
            or run.get("correctness") != 1
            or run.get("strict_validity") != 1
            or not math.isfinite(metric)
            or SHA256.fullmatch(str(run.get("job_evidence_sha256", ""))) is None
        ):
            raise ValueError("a Codex rollout lacks complete valid production evidence")
        models.add(str(run.get("model", "")))
        trials.add(str(run.get("trial_id", "")))
        evidence.add(str(run["job_evidence_sha256"]))
    if min(len(models), len(trials), len(evidence)) < 3 or "" in models | trials:
        raise ValueError("three distinct Codex models and trials are required")
    return report


def _validate_formal_oracle(path: Path, *, digest: str) -> dict:
    report = _read_json(path)
    rows = report.get("rows")
    if (
        report.get("schema_version") != 1
        or report.get("task") != TASK_NAME
        or report.get("execution_protocol") != "trusted_image_reference_calibration"
        or report.get("scoring_mode") != "strict_reference"
        or report.get("image_digest_sha256") != digest
        or not isinstance(rows, list)
        or len(rows) != 1
    ):
        raise ValueError("formal oracle report is stale or malformed")
    row = rows[0]
    if row.get("panel_fingerprint_sha256") != PANEL_FINGERPRINT:
        raise ValueError("formal oracle report used the wrong panel")
    metrics: list[float] = []
    for method in ("baseline", "L1", "L2", "L3"):
        result = row.get(method)
        if (
            not isinstance(result, dict)
            or result.get("run_ok") != 1
            or result.get("correctness") != 1.0
            or result.get("output_count") != EXPECTED_CASES
            or (method != "baseline" and result.get("validity") != 1.0)
        ):
            raise ValueError("formal oracle did not complete the reference ladder")
        metric = float(result.get("metric", float("nan")))
        if not math.isfinite(metric):
            raise ValueError("formal oracle metric is invalid")
        metrics.append(metric)
    if any(upper <= lower for lower, upper in zip(metrics, metrics[1:])):
        raise ValueError("formal oracle ladder is not monotonic")
    return {
        "execution_protocol": "trusted_image_reference_calibration",
        "formal_report_sha256": _sha256(path),
        "correctness": 1,
        "refs_monotonic": 1,
        "evaluated_cases": EXPECTED_CASES,
        "reference_metrics": dict(zip(("baseline", "L1", "L2", "L3"), metrics)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-dir", type=Path, required=True)
    parser.add_argument("--image-digest-sha256", required=True)
    parser.add_argument("--oracle-job", type=Path)
    parser.add_argument("--formal-oracle-report", type=Path)
    parser.add_argument("--nop-job", type=Path, required=True)
    parser.add_argument("--agent-job", action="append", default=[])
    parser.add_argument("--agent-calibration-report", type=Path)
    parser.add_argument("--generator-revision-sha256", required=True)
    parser.add_argument("--validity-reference-sha256", required=True)
    parser.add_argument("--handout-tree-sha256", required=True)
    parser.add_argument("--scoring-tree-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    digest = args.image_digest_sha256.removeprefix("sha256:")
    if SHA256.fullmatch(digest) is None:
        parser.error("image digest must be one SHA-256 value")
    task_config = tomllib.loads((args.task_dir / "task.toml").read_text(encoding="utf-8"))
    expected_image = task_config.get("environment", {}).get("docker_image", "")
    if re.fullmatch(r"ghcr\.io/[^@]+@sha256:" + digest, expected_image) is None:
        raise ValueError("task directory is not pinned to the declared official image")
    parsed_jobs: list[tuple[str, Path]] = []
    for value in args.agent_job:
        model, separator, path = value.partition("=")
        if not separator or not model or not path:
            parser.error("--agent-job must be MODEL=PATH")
        parsed_jobs.append((model, Path(path).resolve()))
    if args.agent_calibration_report is not None and parsed_jobs:
        parser.error("use either --agent-calibration-report or --agent-job")
    if args.agent_calibration_report is None and (
        len(parsed_jobs) != 3 or len({model for model, _ in parsed_jobs}) != 3
    ):
        parser.error("exactly three distinct model jobs are required")
    if (args.oracle_job is None) == (args.formal_oracle_report is None):
        parser.error("use exactly one of --oracle-job or --formal-oracle-report")

    oracle = (
        _validate_job(
            args.oracle_job.resolve(),
            expected_agent="oracle",
            expected_model=None,
            image_digest=digest,
            task_dir=args.task_dir.resolve(),
        )
        if args.oracle_job is not None
        else None
    )
    nop = _validate_job(
        args.nop_job.resolve(),
        expected_agent="nop",
        expected_model=None,
        image_digest=digest,
        task_dir=args.task_dir.resolve(),
    )
    shared = {
        "schema_version": 1,
        "task": TASK_NAME,
        "decision": "passed",
        "image_digest_sha256": digest,
        "panel_fingerprint_sha256": PANEL_FINGERPRINT,
        "task_toml_sha256": _sha256(args.task_dir / "task.toml"),
    }
    oracle_evidence = (
        {
            **shared,
            "execution_protocol": "production_modal_oracle",
            "task_checksum_sha256": oracle["task_checksum_sha256"],
            "job_evidence_sha256": oracle["job_evidence_sha256"],
            **oracle["detail"],
        }
        if oracle is not None
        else {
            **shared,
            **_validate_formal_oracle(
                args.formal_oracle_report.resolve(), digest=digest
            ),
        }
    )
    nop_evidence = {
        **shared,
        "execution_protocol": "production_modal_nop",
        "task_checksum_sha256": nop["task_checksum_sha256"],
        "job_evidence_sha256": nop["job_evidence_sha256"],
        **nop["detail"],
    }
    if oracle_evidence.get("correctness") != 1 or oracle_evidence.get("refs_monotonic") != 1:
        raise ValueError("oracle did not reproduce the complete reference ladder")
    if float(nop_evidence.get("reward", 1.0)) != 0.0:
        raise ValueError("nop did not receive zero reward")
    if args.agent_calibration_report is not None:
        calibration = _validate_agent_calibration(
            args.agent_calibration_report.resolve(),
            formal_report=args.formal_oracle_report,
            digest=digest,
            task_dir=args.task_dir.resolve(),
            generator_revision_sha256=args.generator_revision_sha256,
            validity_reference_sha256=args.validity_reference_sha256,
            handout_tree_sha256=args.handout_tree_sha256,
            scoring_tree_sha256=args.scoring_tree_sha256,
        )
    else:
        runs = []
        for model, path in parsed_jobs:
            job = _validate_job(
                path,
                expected_agent="terminus-2",
                expected_model=model,
                image_digest=digest,
                task_dir=args.task_dir.resolve(),
            )
            detail = job["detail"]
            calls = _loop_test_calls(job["trial_dir"] / "agent" / "trajectory.json")
            if calls > 10:
                raise ValueError(f"{path} exceeded the public loop-test call budget")
            metric = float(detail.get("agent_metric", float("nan")))
            if detail.get("correctness") != 1 or not 0.0 <= metric <= 1.0:
                raise ValueError(f"{path} did not produce one complete valid output stream")
            runs.append(
                {
                    "model": model,
                    "job_evidence_sha256": job["job_evidence_sha256"],
                    "task_checksum_sha256": job["task_checksum_sha256"],
                    "status": "completed",
                    "correctness": int(detail.get("correctness", 0)),
                    "agent_metric": metric,
                    "agent_validity": float(detail.get("validity", 0.0)),
                    "loop_test_calls": calls,
                }
            )
        calibration = {
            **shared,
            "execution_protocol": "production_modal_jailed_terminus2",
            "generator_revision_sha256": args.generator_revision_sha256,
            "validity_reference_sha256": args.validity_reference_sha256,
            "handout_tree_sha256": args.handout_tree_sha256,
            "scoring_tree_sha256": args.scoring_tree_sha256,
            "runs": runs,
        }
    _write_json(args.output_dir / "oracle_e2e_v1.json", oracle_evidence)
    _write_json(args.output_dir / "nop_e2e_v1.json", nop_evidence)
    _write_json(args.output_dir / "agent_calibration_v1.json", calibration)
    print("production evidence validated and written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
