#!/usr/bin/env python3
"""Fail-closed final verifier with a live agent score and signed anchors."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

# Modal initializes these variables from the sandbox CPU allocation. Pin the
# evaluator and its candidate children before importing numerical libraries.
os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
    OPENBLAS_CORETYPE="Haswell",
)


def _reexec_venv() -> None:
    if os.environ.get("TASK_ORACLE_REEXEC") == "1":
        return
    executable = os.environ.get(
        "TASK_GRADER_PYTHON", "/opt/frontierstats-venv/bin/python"
    )
    if not os.path.exists(executable) or os.path.abspath(executable) == os.path.abspath(
        sys.executable
    ):
        return
    clean = {
        key: value
        for key, value in os.environ.items()
        if key not in ("PYTHONPATH", "PYTHONHOME")
    }
    clean["TASK_ORACLE_REEXEC"] = "1"
    os.execve(executable, [executable, "-I", os.path.abspath(__file__)], clean)


_reexec_venv()
TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
sys.path.insert(0, os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"))

import rerun_ladder  # noqa: E402

sys.path.insert(0, str(TESTS / "_solution"))
import reference_bundle  # noqa: E402

import simulator as public_generator  # noqa: E402
import release  # noqa: E402
import final_panel  # noqa: E402
from evaluation_budget import (  # noqa: E402
    bounded_evaluation,
    evaluation_wall_sec,
    remaining_time,
)
from pipeline import step_1_submission as submission  # noqa: E402
from pipeline import step_2_runner as runner  # noqa: E402
from pipeline import step_3_scorer as scorer  # noqa: E402

TASK_ID = "subgraph_discovery"


def _release_panel(tests_dir: Path) -> final_panel.ReleasePanel:
    return final_panel.load_release_panel(
        os.environ.get(
            "TASK_PRIVATE_PANEL_PATH",
            str(tests_dir / "private" / final_panel.PANEL_FILENAME),
        )
    )


def _generator_revision(tests_dir: Path) -> str:
    # The reviewed production source is byte-matched to the private copy at build.
    return hashlib.sha256(
        (tests_dir / "hidden_generator.py").read_bytes()
        + (tests_dir / "production_generator.py").read_bytes()
    ).hexdigest()


def _combine_runs(*runs: dict) -> dict:
    if any(run.get("status") != "ok" for run in runs):
        return {
            "status": "error",
            "records": [],
            "outputs": [],
            "elapsed_s": sum(float(run.get("elapsed_s", 0.0)) for run in runs),
            "peak_memory_mb": max(
                (float(run.get("peak_memory_mb", 0.0)) for run in runs), default=0.0
            ),
        }
    return {
        "status": "ok",
        "records": [record for run in runs for record in run.get("records", [])],
        "outputs": [output for run in runs for output in run.get("outputs", [])],
        "elapsed_s": sum(float(run.get("elapsed_s", 0.0)) for run in runs),
        "peak_memory_mb": max(
            (float(run.get("peak_memory_mb", 0.0)) for run in runs), default=0.0
        ),
    }


def _atomic(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    os.chmod(temporary, 0o644)
    os.replace(temporary, path)


def _write_private_audit(value: dict, audit_path=None) -> None:
    configured = audit_path or os.environ.get("TASK_PRIVATE_AUDIT_RECEIPT")
    if not configured:
        raise RuntimeError("private audit receipt path is not configured")
    path = Path(configured)
    if not path.is_absolute():
        raise ValueError("private audit receipt path must be absolute")
    path = path.resolve()
    for boundary_name in ("APP_DIR", "LOG_DIR"):
        boundary = Path(
            os.environ.get(
                boundary_name, "/app" if boundary_name == "APP_DIR" else "/logs"
            )
        ).resolve()
        if path == boundary or path.is_relative_to(boundary):
            raise ValueError(
                "private audit receipt must be outside candidate and public log mounts"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)


def _finite(detail: dict) -> dict:
    return {
        key: int(value) if isinstance(value, bool) else value
        for key, value in detail.items()
        if isinstance(value, (int, float)) and math.isfinite(float(value))
    }


def _write(log_dir: Path, detail: dict, receipt: dict | None = None) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    finite = _finite(detail)
    _atomic(log_dir / "reward.json", {"reward": float(finite.get("reward", 0.0))})
    _atomic(log_dir / "reward_detail.json", finite)
    if receipt is not None:
        _atomic(log_dir / "evaluation_receipt.json", receipt)


def _fail(log_dir: Path, message: str, *, stage: str, exception: Exception) -> None:
    print(f"FAIL: {message}", file=sys.stderr)
    _write(
        log_dir,
        {
            "reward": 0.0,
            "correctness": 0,
            "refs_available": 0,
            "refs_monotonic": 0,
            "reference_failed": int(stage == "reference"),
            "candidate_evaluation_failed": int(stage == "candidate"),
            "setup_failed": int(stage == "setup"),
            "release_blocked": 1,
            "ladder_progress": 0.0,
            "horizon_index": 0.0,
        },
        receipt={
            "status": "error",
            "error": (
                "evaluation_timeout" if isinstance(exception, TimeoutError)
                else "evaluation_failed"
            ),
            "failure_stage": stage,
            "exception_type": type(exception).__name__,
        },
    )
    raise SystemExit(0)


def _segment(value: float, low: float, high: float) -> float:
    if not all(math.isfinite(item) for item in (value, low, high)) or high <= low:
        return 0.0
    return max(0.0, min(1.0, (value - low) / (high - low)))


def _ladder_progress(
    metric: float,
    baseline: float,
    l1: float,
    l2: float,
    l3: float,
    tie: float,
) -> float:
    credit_floor = baseline + 2.0 * tie
    if metric < credit_floor:
        return 0.0
    if metric < l1:
        return _segment(metric, credit_floor, l1)
    if metric < l2:
        return 1.0 + _segment(metric, l1, l2)
    if metric < l3:
        return 2.0 + _segment(metric, l2, l3)
    return 3.0


def _reference_sources(tests_dir):
    tests = Path(tests_dir)
    return {
        "baseline": rerun_ladder.sha256(tests / "_handout" / "candidate.py"),
        **{
            rung: reference_bundle.bundle_sha256(tests / "_solution", rung)
            for rung in ("L1", "L2", "L3")
        },
    }


def _load_references(tests_dir: Path, spec=None) -> dict[str, float]:
    spec = spec or json.loads((tests_dir / "ladder" / "spec.json").read_text())
    return release.load_release(tests_dir, spec, _reference_sources(tests_dir))[
        "audit_scores"
    ]


def _install_reference(rung, destination):
    tests = Path(os.environ.get("TESTS_DIR", TESTS))
    reference_bundle.materialize_bundle(tests / "_solution", rung, destination)


def _ladder_summary(result):
    _, run, score, public_run, public_score, screened_out, receipt = result
    return {
        "metric": float(score.get("metric", 0.0)),
        "validity": float(score.get("validity", 0.0)),
        "utility": float(score.get("utility", 0.0)),
        "strict_validity": int(score.get("strict_validity", 0)),
        "failure_mode": score.get("failure_mode"),
        "execution_ok": run.get("status") == "ok" and score.get("correctness") == 1,
        "worst_gate_ratio": float(score.get("worst_gate_ratio", 1.0)),
        "complete": run.get("status") == "ok"
        and score.get("correctness") == 1
        and public_run.get("status") == "ok"
        and public_score.get("correctness") == 1
        and not screened_out,
        "cases": len(run.get("records", [])),
        "public_cases": len(public_run.get("records", [])),
        "wall_sec": receipt["complete_evaluation_wall_sec"],
        "input_fingerprint_sha256": receipt["input_fingerprint_sha256"],
        "public_input_fingerprint_sha256": receipt["public_input_fingerprint_sha256"],
    }


def _required_reference_bound_keys(generator) -> set[str]:
    """Primary macro groups, retained under the historical validator name."""
    return {str(row["stratum"]) for row in generator.FAMILY_DEFINITIONS if row["plant"] == "null"}


def _validate_reference_bounds(generator, payload: dict) -> None:
    """Validate a fixed nominal policy; measured references cannot relax it."""
    expected = {
        "schema_version": 2,
        "panel_version": generator.PANEL_VERSION,
        "status": "fixed",
        "source": "fixed_nominal_contract",
        "nominal_error": 0.10,
        "screen_confidence_error": 0.01,
        "final_confidence_error": 0.04,
        "adequacy_test": "hoeffding_dominated_binomial_upper_tail",
        "crossing_guard": "events - 1 >= count * nominal_error",
        "intervals": "two_sided_KL_joint_primary_and_diagnostic_rows",
        "reference_relative_allowance": False,
        "calibration": "conditional_dyad_label_randomization",
        "private_background_replicates": 8,
        "resampling_draws": 999,
        "maximum_frozen_batch_size": 4,
        "positive_output_requires_rejection": True,
        "quality": "macro_balanced_mean_jaccard",
        "independence_scope": "procedure_fixed_independently_of_evaluated_panel",
    }
    if not isinstance(payload, dict) or set(payload) != set(expected) | {"primary_null_strata"}:
        raise ValueError("nominal policy fields do not match the fixed contract")
    if any(type(payload[key]) is not type(value) or payload[key] != value for key, value in expected.items()):
        raise ValueError("nominal policy does not match the fixed contract")
    groups = payload["primary_null_strata"]
    if not isinstance(groups, list) or len(groups) != len(set(groups)) or set(groups) != _required_reference_bound_keys(generator):
        raise ValueError("nominal policy primary groups do not match the generator")


def _drain_loop_test() -> None:
    cli = Path("/usr/local/bin/loop-test")
    if not cli.exists():
        return
    import subprocess

    completed = subprocess.run([str(cli), "drain"], timeout=120, check=False)
    if completed.returncode != 0:
        raise RuntimeError("could not drain loop-test")


@bounded_evaluation
def evaluate_candidate(
    app_dir=None, python_executable=None, audit_path=None, resources_prepared=False
):
    tests_dir = Path(os.environ.get("TESTS_DIR", TESTS)).resolve()
    started = time.monotonic()
    app_dir = os.path.abspath(app_dir or os.environ.get("APP_DIR", "/app"))
    app_dir = submission.restore_fixed_files(app_dir, str(tests_dir))
    spec = json.loads((tests_dir / "ladder" / "spec.json").read_text(encoding="utf-8"))
    if not resources_prepared:
        rerun_ladder.select_resources(spec, 0, parallel=False)
    import hidden_generator as generator

    if generator.PANEL_VERSION != spec["held_out"]["panel_version"]:
        raise RuntimeError("private generator panel version does not match ladder spec")
    if (
        generator.COUNT_CONTRACT_REVISION
        != spec["held_out"]["count_contract_revision"]
        or generator.COUNT_CONTRACT_REVISION != final_panel.COUNT_CONTRACT_REVISION
    ):
        raise RuntimeError("private generator count contract does not match the evaluator")
    bounds = json.loads(
        (tests_dir / "calibration" / "reference_bounds.json").read_text(
            encoding="utf-8"
        )
    )
    _validate_reference_bounds(generator, bounds)
    panel = _release_panel(tests_dir)
    root_seed = panel.derive_root("final")
    base_timeout = float(spec["time_limit_sec"])
    timeout = (
        evaluation_wall_sec(corun=True)
        if (resources_prepared and base_timeout == 5100.0)
        else base_timeout
    )
    deadline = started + timeout
    screen_run = runner.run_suite(
        app_dir,
        generator.screen_suite(root_seed),
        remaining_time(deadline),
        python_executable=python_executable,
    )
    screen_score = scorer.score_suite(
        screen_run.get("records", []),
        screen_run.get("outputs", []),
        screen_run.get("elapsed_s", timeout),
        reference_bounds=bounds,
        stage="screen",
    )
    screened_out = (
        screen_run.get("status") != "ok"
        or int(screen_score.get("correctness", 0)) != 1
        or int(screen_score.get("screening_reject", 0)) == 1
    )
    if screened_out:
        run, score = screen_run, screen_score
        public_run = {
            "status": "not_run",
            "records": [],
            "outputs": [],
            "elapsed_s": 0.0,
        }
        public_score = {"utility": 0.0, "correctness": 0}
    else:
        remaining = remaining_time(deadline)
        confirm_run = runner.run_suite(
            app_dir,
            generator.confirm_suite(root_seed),
            remaining,
            python_executable=python_executable,
        )
        remaining = remaining_time(deadline)
        stability_run = runner.run_suite(
            app_dir,
            generator.stability_suite(root_seed),
            remaining,
            python_executable=python_executable,
        )
        run = _combine_runs(screen_run, confirm_run, stability_run)
        score = scorer.score_suite(
            run.get("records", []),
            run.get("outputs", []),
            run.get("elapsed_s", timeout),
            reference_bounds=bounds,
            stage="final",
        )
        remaining = remaining_time(deadline)
        public_run = runner.run_suite(
            app_dir,
            public_generator.iter_suite(root_seed % (2**63 - 1), 16),
            remaining,
            python_executable=python_executable,
        )
        public_score = scorer.score_suite(
            public_run.get("records", []),
            public_run.get("outputs", []),
            public_run.get("elapsed_s", remaining),
            strict=False,
        )
    evaluation_ok = (
        run.get("status") == "ok"
        and int(score.get("correctness", 0)) == 1
        and public_run.get("status") == "ok"
        and int(public_score.get("correctness", 0)) == 1
        and not screened_out
    )
    score = dict(score)
    if not evaluation_ok:
        score["metric"] = 0.0
    metric = float(score.get("metric", 0.0))
    input_fingerprint = hashlib.sha256(
        "".join(record["input_sha256"] for record in run.get("records", [])).encode(
            "ascii"
        )
    ).hexdigest()
    receipt = final_panel.public_audit_manifest(
        panel,
        run.get("records", []),
        _generator_revision(tests_dir),
        phase="screen" if screened_out else "final",
    )
    receipt.update(
        {
            "input_fingerprint_sha256": input_fingerprint,
            "panel_version": generator.PANEL_VERSION,
            "family_definition_sha256": generator.FAMILY_DEFINITION_SHA256,
            "panel_fingerprint": generator.panel_fingerprint(root_seed, "final"),
            "case_count": len(run.get("records", [])),
            "peak_memory_mb": round(float(run.get("peak_memory_mb", 0.0)), 4),
            "agent_metric": round(metric, 12),
            "reference_calibration_sha256": hashlib.sha256(
                (tests_dir / "calibration" / "reference_bounds.json").read_bytes()
            ).hexdigest(),
        }
    )
    receipt["public_input_fingerprint_sha256"] = hashlib.sha256(
        "".join(
            record["input_sha256"] for record in public_run.get("records", [])
        ).encode("ascii")
    ).hexdigest()
    receipt["public_diagnostic_cases"] = len(public_run.get("records", []))
    receipt["complete_evaluation_wall_sec"] = time.monotonic() - started
    try:
        _write_private_audit(
            {
                **receipt,
                "root_seed_hex": f"{root_seed:064x}",
                "task_id": TASK_ID,
            },
            audit_path=audit_path,
        )
    except Exception as exc:
        raise RuntimeError("private audit receipt failed") from exc
    return spec, run, score, public_run, public_score, screened_out, receipt


def main() -> None:
    tests_dir = Path(os.environ.get("TESTS_DIR", TESTS)).resolve()
    log_dir = Path(os.environ.get("LOG_DIR", "/logs/verifier"))
    failure_stage = "setup"
    try:
        _drain_loop_test()
        spec = json.loads((tests_dir / "ladder" / "spec.json").read_text())
        failure_stage = "reference"
        references = _load_references(tests_dir, spec)
        baseline = float(references["baseline"])
        failure_stage = "setup"
        with rerun_ladder.live_references(
            tests_dir, spec, evaluate_candidate, _ladder_summary, _install_reference
        ) as collect:
            failure_stage = "candidate"
            result = evaluate_candidate(resources_prepared=True)
            failure_stage = "reference"
            live = collect()
            failure_stage = "setup"
            rerun_ladder.check_inputs(_ladder_summary(result), live)
        spec, run, score, public_run, public_score, screened_out, receipt = result
        log_dir.mkdir(parents=True, exist_ok=True)
        _atomic(log_dir / "ladder_rerun_receipt.json", live)
        failure_stage = "reference"
        binding = release.reference_binding(tests_dir, spec)
        failure_stage = "setup"
        _atomic(log_dir / "reference_binding.json", binding)
        release_blocked = bool(spec.get("release_blocked", True))
        failure_stage = "reference"
        references.update(
            {rung: live["references"][rung]["metric"] for rung in ("L1", "L2", "L3")}
        )
    except Exception as exc:
        _fail(
            log_dir, f"evaluation failed: {type(exc).__name__}: {exc}",
            stage=failure_stage, exception=exc,
        )

    horizon = float(spec["horizon"]["value"])
    tie = float(spec["tie_tolerance"])
    monotonic = (
        references["L1"] - baseline > tie
        and references["L2"] - references["L1"] > tie
        and references["L3"] - references["L2"] > tie
        and horizon - references["L3"] > tie
    )
    refs_available = monotonic and not release_blocked
    metric = float(score.get("metric", 0.0))
    all_ok = (
        run.get("status") == "ok"
        and int(score.get("correctness", 0)) == 1
        and public_run.get("status") == "ok"
        and int(public_score.get("correctness", 0)) == 1
        and not screened_out
    )
    if refs_available and all_ok:
        progress = _ladder_progress(
            metric,
            baseline,
            references["L1"],
            references["L2"],
            references["L3"],
            tie,
        )
        horizon_index = _segment(metric, references["L3"], horizon) ** float(
            spec["horizon"]["gamma"]
        )
        reward = progress + horizon_index
    else:
        progress = horizon_index = reward = 0.0

    f5_non_generalizing = int(
        float(public_score.get("metric", 0.0)) > 0.0
        and (metric <= 0.0 or float(score.get("thresholded_pass_rate", 0.0)) < 1.0)
    )

    detail = {
        "reward": round(reward, 6),
        "agent_metric": round(metric, 9),
        "baseline_metric": round(baseline, 9),
        "l1_metric": round(references["L1"], 9),
        "l2_metric": round(references["L2"], 9),
        "l3_metric": round(references["L3"], 9),
        "l1_clear": int(refs_available and metric >= references["L1"] - tie),
        "l2_clear": int(refs_available and metric >= references["L2"] - tie),
        "l3_clear": int(refs_available and metric >= references["L3"] - tie),
        "ladder_progress": round(progress, 6),
        "horizon_index": round(horizon_index, 6),
        "correctness": int(all_ok),
        "refs_available": int(refs_available),
        "refs_monotonic": int(monotonic),
        "reference_failed": int(not monotonic),
        "release_blocked": int(release_blocked),
        "validity": float(score.get("validity", 0.0)),
        "utility": float(score.get("utility", 0.0)),
        "mean_recall": float(score.get("mean_recall", 0.0)),
        "low_recall": float(score.get("low_recall", 0.0)),
        "mean_jaccard": float(score.get("mean_jaccard", 0.0)),
        "mean_f1": float(score.get("mean_f1", 0.0)),
        "mean_precision": float(score.get("mean_precision", 0.0)),
        "mean_false_discovery_proportion": float(score.get("mean_false_discovery_proportion", 0.0)),
        "nominal_adequacy_pass": int(score.get("nominal_adequacy_pass", 0)),
        "nominal_upper_certified": int(score.get("nominal_upper_certified", 0)),
        "candidate_evaluation_ratio": float(
            score.get("candidate_evaluation_ratio", 1.0)
        ),
        "worst_gate_ratio": float(score.get("worst_gate_ratio", float("inf"))),
        "regression": int(metric + tie < baseline),
        "screened_out": int(screened_out),
        "thresholded_pass_rate": float(score.get("thresholded_pass_rate", 0.0)),
        "f5_non_generalizing": f5_non_generalizing,
        "stability": float(score.get("stability", 0.0)),
        "development_utility": float(public_score.get("utility", 0.0)),
        "development_to_hidden_gap": float(public_score.get("utility", 0.0))
        - float(score.get("utility", 0.0)),
        "dynamics_infer_wall_sec": round(float(run.get("elapsed_s", 0.0)), 4),
        "peak_memory_mb": round(float(run.get("peak_memory_mb", 0.0)), 4),
        "simulator_calls": len(run.get("records", [])),
        "complete_evaluation_wall_sec": receipt["complete_evaluation_wall_sec"],
        "complete_verifier_wall_sec": live["total_wall_sec"],
        "ladder_rerun": 1,
        **{
            f"{rung.lower()}_wall_sec": value["wall_sec"]
            for rung, value in live["references"].items()
        },
        "candidate_evaluations": int(
            sum(
                int(output.get("candidate_evaluations", 0))
                for output in run.get("outputs", [])
            )
        ),
    }
    _write(log_dir, detail, receipt)
    print(json.dumps(detail, sort_keys=True), file=sys.stderr)


if __name__ == "__main__":
    main()
