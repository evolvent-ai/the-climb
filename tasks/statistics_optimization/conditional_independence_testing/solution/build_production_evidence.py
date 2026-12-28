#!/usr/bin/env python3
"""Validate production Harbor jobs and build source-bound release evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tomllib
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK / "tests"))
import final_panel  # noqa: E402

TASK_NAME = "frontierstats-shift-robust-cit"
PANEL_FINGERPRINT = final_panel.EXPECTED_PANEL_FINGERPRINT_SHA256
EXPECTED_CASES = final_panel.EXPECTED_CASES
SHA256 = re.compile(r"[0-9a-f]{64}")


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


def _pinned_image(task_dir: Path, digest: str) -> str:
    config = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    image = config.get("environment", {}).get("docker_image", "")
    if re.fullmatch(r"ghcr\.io/[^@]+@sha256:" + digest, image) is None:
        raise ValueError("task directory is not pinned to the declared official image")
    return image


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
        trial_dir / "artifacts" / "protected-audit" / "collection.json",
        trial_dir / "artifacts" / "protected-audit" / "final-evaluation.json",
        trial_dir / "artifacts" / "protected-audit" / "final-evaluation.source.tar.gz",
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
        or environment.get("force_build") is not False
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
        or manifest.get("phase") != "final"
        or manifest.get("cases") != EXPECTED_CASES
        or detail.get("evaluated_cases") != EXPECTED_CASES
        or reward.get("reward") != detail.get("reward")
    ):
        raise ValueError(f"{job_dir} did not use the fixed release panel")
    checksum = result.get("task_checksum")
    if not isinstance(checksum, str) or SHA256.fullmatch(checksum) is None:
        raise ValueError(f"{job_dir} has no task checksum")
    _validate_collected_execution(trial_dir, _pinned_image(task_dir, image_digest), expected_agent)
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


def _validate_collected_execution(trial: Path, expected_image: str, agent: str) -> None:
    from sign_release import _current_hashes
    from reference_artifacts import reference_manifest

    root = trial / 'artifacts/protected-audit'
    collection = _read_json(root / 'collection.json')
    receipt = _read_json(root / 'final-evaluation.json')
    files = ('final-evaluation.json', 'final-evaluation.source.tar.gz')
    method = 'baseline' if agent == 'nop' else 'L3'
    expected_source = reference_manifest(TASK / 'tests', method)
    if (collection.get('complete') is not True
            or collection.get('tests_upload') is not False
            or collection.get('image') != expected_image
            or collection.get('cpu_allocation') != [4, 4]
            or collection.get('memory_allocation') != [16384, 16384]
            or collection.get('files') != {name: _sha256(root / name) for name in files}
            or receipt.get('status') != 'complete'
            or receipt.get('phase') != 'final'
            or receipt.get('completed_cases') != EXPECTED_CASES
            or receipt.get('panel_fingerprint_sha256') != PANEL_FINGERPRINT
            or receipt.get('protocol_sha256') != _current_hashes()['protocol_sha256']
            or receipt.get('source_archive_sha256') != _sha256(root / files[1])
            or any(receipt.get(key) != value for key, value in expected_source.items())):
        raise ValueError('production execution image, resources, source or receipts differ')


def _validate_agent_calibration(path: Path, *, digest: str, formal_report: Path) -> dict:
    from sign_release import _validate_agent_calibration as validate_native

    report = _read_json(path)
    formal = _read_json(formal_report)
    validate_native(report, digest, _sha256(formal_report),
                    float(formal["rows"][0]["L3"]["metric"]))
    return report


def _validate_formal_oracle(path: Path, *, digest: str) -> dict:
    from sign_release import _validate_report

    report = _read_json(path)
    row = _validate_report(report, 1, digest)[0]
    if (row.get("panel_fingerprint_sha256") != PANEL_FINGERPRINT
            or row.get("panel_version") != final_panel.PANEL_VERSION):
        raise ValueError("formal oracle report used the wrong panel")
    return {
        "execution_protocol": "production_jailed_reference_calibration",
        "formal_report_sha256": _sha256(path),
        "correctness": 1, "refs_monotonic": 1, "evaluated_cases": EXPECTED_CASES,
        "reference_metrics": {name: row[name]["metric"] for name in ("baseline", "L1", "L2", "L3")},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-dir", type=Path, required=True)
    parser.add_argument("--image-digest-sha256", required=True)
    parser.add_argument("--oracle-job", type=Path)
    parser.add_argument("--formal-oracle-report", type=Path, required=True)
    parser.add_argument("--nop-job", type=Path, required=True)
    parser.add_argument("--agent-calibration-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    digest = args.image_digest_sha256.removeprefix("sha256:")
    if SHA256.fullmatch(digest) is None:
        parser.error("image digest must be one SHA-256 value")
    _pinned_image(args.task_dir, digest)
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
    calibration = _validate_agent_calibration(
        args.agent_calibration_report.resolve(), digest=digest,
        formal_report=args.formal_oracle_report.resolve(),
    )
    _write_json(args.output_dir / "oracle_e2e_v1.json", oracle_evidence)
    _write_json(args.output_dir / "nop_e2e_v1.json", nop_evidence)
    _write_json(args.output_dir / "agent_calibration_v1.json", calibration)
    print("production evidence validated and written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
