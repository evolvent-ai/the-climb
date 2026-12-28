#!/usr/bin/env python3
"""Fail-closed final verifier with a live agent score and signed anchors."""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import sys
import tempfile
import time
from contextlib import contextmanager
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

import final_panel  # noqa: E402
import simulator as public_generator  # noqa: E402
from evaluation_budget import (  # noqa: E402
    EVALUATION_WALL_SEC,
    bounded_evaluation,
    evaluation_wall_sec,
    remaining_time,
)
from pipeline import step_1_submission as submission  # noqa: E402
from pipeline import step_2_runner as runner  # noqa: E402
from pipeline import step_3_scorer as scorer  # noqa: E402

TASK_ID = "high_dimensional_inference"
_TIMING_DIRECTORY = Path("/logs/verifier/hd-evaluation-timing")


def _exception_frames(exception: BaseException | None) -> list[dict]:
    """Keep suppressed timeout context too, but never messages or frame locals."""
    chain, seen = [], set()
    while exception is not None and id(exception) not in seen and len(chain) < 8:
        seen.add(id(exception))
        frames = []
        traceback = exception.__traceback__
        while traceback is not None:
            code = traceback.tb_frame.f_code
            frames.append(
                {"file": code.co_filename, "function": code.co_name,
                 "line": traceback.tb_lineno}
            )
            traceback = traceback.tb_next
        chain.append(
            {"type": type(exception).__name__, "frames": frames[-32:],
             "context_suppressed": exception.__suppress_context__}
        )
        exception = exception.__cause__ or exception.__context__
    return chain


class _EvaluationTiming:
    """Private in-memory observations; no change to the shared protocol clock."""

    def __init__(self) -> None:
        self.started = time.monotonic()  # Before entry to bounded_evaluation.
        self.evaluation_started = None
        self.deadline = None
        self.tests_dir = TESTS
        self.source_hashes = {"candidate.py": None, "config.yaml": None}
        self.completed_phases = []
        self.current_phase = None
        self.progress = {}
        self.first_exception_offset = None
        self.first_exception_phase = None
        self.first_exception = []
        self.screened_out = None

    def observe_exception(self, exception: BaseException) -> None:
        if self.first_exception_offset is None:
            self.first_exception_offset = time.monotonic() - self.started
            self.first_exception_phase = (
                self.current_phase["name"] if self.current_phase is not None else None
            )
            self.first_exception = _exception_frames(exception)

    @contextmanager
    def phase(self, name: str):
        started = time.monotonic()
        self.current_phase = {"name": name, "started_offset_sec": started - self.started}
        try:
            yield
        except BaseException as exc:
            self.observe_exception(exc)
            self.current_phase["observed_elapsed_sec"] = time.monotonic() - started
            raise
        else:
            self.completed_phases.append(
                {**self.current_phase, "elapsed_sec": time.monotonic() - started}
            )
            self.current_phase = None

    def bind_app(self, app_dir: str) -> None:
        # These are observations of the live files before any suite, not a
        # guarantee against concurrent edits. Hash failures are diagnostic only.
        for name in ("candidate.py", "config.yaml"):
            try:
                self.source_hashes[name] = rerun_ladder.sha256(Path(app_dir) / name)
            except Exception:  # noqa: BLE001
                self.source_hashes[name] = None

    def run_suite(self, name, app_dir, records, timeout_s, *, python_executable):
        progress = {
            "records_yielded": 0, "roundtrips_completed": 0,
            "iterator_setup_elapsed_sec": 0.0,
            "generation_elapsed_sec": 0.0, "roundtrip_elapsed_sec": 0.0,
            "pending_roundtrip_started_offset_sec": None,
            "pending_roundtrip_elapsed_sec": 0.0,
            "iterator_exhausted": False, "runner_status": None,
        }
        self.progress[name] = progress
        try:
            result = runner.run_suite(
                app_dir, _TimedRecords(records, self, progress), timeout_s,
                python_executable=python_executable,
            )
            progress["runner_status"] = result.get("status")
            return result
        finally:
            pending = progress["pending_roundtrip_started_offset_sec"]
            if pending is not None:
                # Includes any runner cleanup before this observation.
                progress["pending_roundtrip_elapsed_sec"] = (
                    time.monotonic() - self.started - pending
                )


class _TimedRecords:
    """Observe only iter/next; preserve the underlying exception objects."""

    def __init__(self, records, timing, progress):
        self.records, self.timing, self.progress = records, timing, progress
        self.iterator = None

    def __iter__(self):
        if self.iterator is None:
            started = time.monotonic()
            try:
                self.iterator = iter(self.records)
            except BaseException as exc:
                self.timing.observe_exception(exc)
                raise
            finally:
                self.progress["iterator_setup_elapsed_sec"] += time.monotonic() - started
        return self

    def __next__(self):
        if self.iterator is None:
            iter(self)
        progress = self.progress
        pending = progress["pending_roundtrip_started_offset_sec"]
        if pending is not None:
            # The parent protocol requested another record. This does not prove
            # a child solve started, succeeded or completed.
            progress["roundtrips_completed"] += 1
            progress["roundtrip_elapsed_sec"] += time.monotonic() - self.timing.started - pending
            progress["pending_roundtrip_started_offset_sec"] = None
        started = time.monotonic()
        try:
            record = next(self.iterator)
        except StopIteration:
            progress["iterator_exhausted"] = True
            raise
        except BaseException as exc:
            self.timing.observe_exception(exc)
            raise
        finally:
            progress["generation_elapsed_sec"] += time.monotonic() - started
        progress["records_yielded"] += 1
        progress["pending_roundtrip_started_offset_sec"] = time.monotonic() - self.timing.started
        return record


def _write_evaluation_timing(timing, exception, audit_path, resources_prepared, ended):
    """Called only after bounded_evaluation has disabled its alarm."""
    tests = timing.tests_dir
    identities = {}
    for name in (
        "verify.py", "evaluation_budget.py", "protocol.py", "final_panel.py",
        "pipeline/step_2_runner.py", "pipeline/step_3_scorer.py", "ladder/spec.json",
    ):
        try:
            identities[name] = rerun_ladder.sha256(tests / name)
        except OSError:
            identities[name] = None
    try:
        spec = json.loads((tests / "ladder/spec.json").read_text(encoding="utf-8"))
        protocol_sha256 = rerun_ladder.protocol_binding(tests, spec)["sha256"]
    except Exception:  # noqa: BLE001 - partial receipts are useful before load
        protocol_sha256 = None
    try:
        usage = rerun_ladder.resource_usage()
    except Exception:  # noqa: BLE001
        usage = None
    # live_references supplies these exact private audit basenames. Other
    # callers retain an honest generic candidate role, without a new API.
    role = "candidate"
    if audit_path is not None:
        audit = Path(audit_path)
        if audit.parent.name == "live_ladder" and audit.name in {
            "L1-evaluation.json", "L2-evaluation.json", "L3-evaluation.json",
        }:
            role = audit.name.split("-", 1)[0]
    value = {
        "schema_version": "hd-evaluation-timing-v1", "task_id": TASK_ID,
        "role": role, "pid": os.getpid(), "owner_uid": os.geteuid(),
        "resources_prepared": resources_prepared,
        "outcome": "raised" if exception is not None else "returned",
        "screened_out": timing.screened_out,
        "source_sha256_before_suites": timing.source_hashes,
        "source_observation": "live_files_after_restore_not_snapshot_binding",
        "grader_sha256_after_bounded_call": identities,
        "protocol_sha256_after_bounded_call": protocol_sha256,
        "intended_alarm_wall_sec": evaluation_wall_sec(
            corun=bool(resources_prepared)
        ),
        "bounded_entry_observed_monotonic_sec": timing.started,
        "evaluation_started_monotonic_sec": timing.evaluation_started,
        "suite_deadline_monotonic_sec": timing.deadline,
        "signal_delivery_monotonic_sec": None,
        "first_exception_observed_offset_sec": timing.first_exception_offset,
        "first_exception_phase": timing.first_exception_phase,
        "bounded_exit_offset_sec": ended,
        "unwind_after_first_observation_sec": (
            ended - timing.first_exception_offset
            if timing.first_exception_offset is not None else None
        ),
        "completed_phases": timing.completed_phases,
        "current_phase": timing.current_phase, "suites": timing.progress,
        "first_observed_exception": timing.first_exception,
        "exception_chain": _exception_frames(exception),
        "resources_observed_after_bounded_call": usage,
    }
    # This specific subtree is absent from both agent/candidate namespaces and
    # is recursively collected by Harbor after final verification. Unlike task
    # artifacts (collected before final), it also retains the final/reference
    # receipts. The native verifier only removes stale reward files here.
    directory = _TIMING_DIRECTORY
    if not directory.is_absolute() or directory.resolve() != directory:
        raise ValueError("timing directory must be absolute and free of symlinks")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid():
        raise ValueError("timing directory must be grader-owned")
    directory.chmod(0o700)
    descriptor, name = tempfile.mkstemp(
        prefix=f"{role}-{os.getpid()}-", suffix=".tmp", dir=directory
    )
    temporary = Path(name)
    try:
        value["invocation_id"] = temporary.stem
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        os.replace(temporary, temporary.with_suffix(".json"))  # mkstemp: 0600
    finally:
        temporary.unlink(missing_ok=True)


def _release_panel(tests_dir: Path) -> final_panel.ReleasePanel:
    configured = os.environ.get("TASK_PRIVATE_PANEL_PATH")
    path = (
        Path(configured)
        if configured
        else tests_dir / "private" / final_panel.PANEL_FILENAME
    )
    return final_panel.load_release_panel(path)


def _generator_revision(tests_dir: Path) -> str:
    digest = hashlib.sha256()
    digest.update((tests_dir / "hidden_generator.py").read_bytes())
    private_revision = os.environ.get("TASK_PRIVATE_GENERATOR_SHA256", "").strip()
    revision_file = os.environ.get("TASK_PRIVATE_GENERATOR_SHA256_FILE")
    if not private_revision and revision_file:
        private_revision = Path(revision_file).read_text(encoding="ascii").strip()
    if not private_revision and os.environ.get("TASK_UNSAFE_LOCAL_RUN") == "1":
        private_revision = hashlib.sha256(
            (tests_dir / "production_generator.py").read_bytes()
        ).hexdigest()
    if len(private_revision) != 64 or any(
        character not in "0123456789abcdef" for character in private_revision
    ):
        raise RuntimeError("private generator revision is unavailable")
    digest.update(private_revision.encode("ascii"))
    return digest.hexdigest()


def _combine_runs(*runs: dict) -> dict:
    if any(run.get("status") != "ok" for run in runs):
        return {
            "status": "error",
            "records": [],
            "outputs": [],
            "elapsed_s": sum(float(run.get("elapsed_s", 0.0)) for run in runs),
            "wall_elapsed_s": sum(
                float(run.get("wall_elapsed_s", run.get("elapsed_s", 0.0)))
                for run in runs
            ),
            "generator_elapsed_s": sum(
                float(run.get("generator_elapsed_s", 0.0)) for run in runs
            ),
            "peak_memory_mb": max(
                (float(run.get("peak_memory_mb", 0.0)) for run in runs), default=0.0
            ),
        }
    return {
        "status": "ok",
        "records": [record for run in runs for record in run.get("records", [])],
        "outputs": [output for run in runs for output in run.get("outputs", [])],
        "elapsed_s": sum(float(run.get("elapsed_s", 0.0)) for run in runs),
        "wall_elapsed_s": sum(
            float(run.get("wall_elapsed_s", run.get("elapsed_s", 0.0))) for run in runs
        ),
        "generator_elapsed_s": sum(
            float(run.get("generator_elapsed_s", 0.0)) for run in runs
        ),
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
    configured = audit_path or os.environ.get(
        "TASK_PRIVATE_AUDIT_RECEIPT",
        str(TESTS / "private" / "evaluation_audit.json"),
    )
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
            rung: rerun_ladder.sha256(tests / "_solution" / rung / "candidate.py")
            for rung in ("L1", "L2", "L3")
        },
    }


def _load_references(tests_dir: Path, spec=None) -> dict[str, float]:
    spec = spec or json.loads((tests_dir / "ladder" / "spec.json").read_text())
    return rerun_ladder.load_release(tests_dir, spec, _reference_sources(tests_dir))[
        "audit_scores"
    ]


def _install_reference(rung, destination):
    import shutil

    tests = Path(os.environ.get("TESTS_DIR", TESTS))
    shutil.copy2(
        tests / "_solution" / rung / "candidate.py", destination / "candidate.py"
    )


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
    target_count = int(generator.TARGET_COUNT)
    keys = {"familywise:pooled"}
    keys.update(f"coordinate:pooled:{index}" for index in range(target_count))
    gate_strata = {
        f"{stratum}:{scale}"
        for stratum in generator.STRATA
        for scale in generator.SCALES
    }
    gate_strata.update(
        f"private-family:{definition['family_id']}"
        for definition in generator.FAMILY_DEFINITIONS
    )
    for gate_stratum in gate_strata:
        keys.add(f"familywise:{gate_stratum}")
        keys.update(
            f"coordinate:{gate_stratum}:{index}" for index in range(target_count)
        )
    return keys


def _validate_reference_bounds(generator, payload: dict) -> None:
    if not isinstance(payload, dict):
        raise TypeError("reference bounds must be an object")
    if payload.get("panel_version") != generator.PANEL_VERSION:
        raise ValueError("reference bounds target a different panel version")
    if (
        payload.get("source") != "frozen_reference_method"
        or payload.get("status") != "frozen"
    ):
        raise ValueError("reference bounds are not frozen reference measurements")
    root_fingerprint = payload.get("root_fingerprint_sha256")
    if (
        not isinstance(root_fingerprint, str)
        or len(root_fingerprint) != 64
        or any(character not in "0123456789abcdef" for character in root_fingerprint)
        or "root_seed_hex" in payload
    ):
        raise ValueError("reference root provenance is not safely fingerprinted")
    reference_source = (
        Path(generator.__file__).resolve().parent / "_reference" / "candidate.py"
    )
    if (
        payload.get("method") != "frozen_validity_reference"
        or not reference_source.is_file()
        or payload.get("source_sha256")
        != hashlib.sha256(reference_source.read_bytes()).hexdigest()
    ):
        raise ValueError("reference bounds do not match the frozen validity source")
    if float(payload.get("base_monte_carlo_allowance", -1.0)) != 0.005:
        raise ValueError("reference bounds use the wrong base allowance")
    if float(payload.get("screen_confidence_error", -1.0)) != 0.01:
        raise ValueError("reference bounds use the wrong screen confidence error")
    if float(payload.get("final_confidence_error", -1.0)) != 0.04:
        raise ValueError("reference bounds use the wrong final confidence error")
    if int(payload.get("reference_reps_per_stratum", 0)) < int(
        generator.REFERENCE_REPS_PER_STRATUM
    ):
        raise ValueError("reference bounds use too few calibration replicates")
    mapping = payload.get("bounds")
    if not isinstance(mapping, dict):
        raise TypeError("reference bound mapping is missing")
    required = _required_reference_bound_keys(generator)
    if set(mapping) != required:
        raise ValueError("reference bound mapping does not match the required gates")
    if any(
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
        for value in mapping.values()
    ):
        raise ValueError("reference bound mapping contains an invalid value")


def _validate_reference_widths(generator, bounds: dict) -> None:
    width_path = Path(os.environ.get("TASK_REFERENCE_WIDTHS_PATH", ""))
    sha_path = Path(os.environ.get("TASK_REFERENCE_WIDTHS_SHA256_FILE", ""))
    generator_path = Path(os.environ.get("TASK_PRIVATE_GENERATOR_PATH", ""))
    if not all(
        path.is_absolute() and path.is_file()
        for path in (width_path, sha_path, generator_path)
    ):
        raise ValueError("frozen reference-width bundle is not configured")
    actual = hashlib.sha256(width_path.read_bytes()).hexdigest()
    if sha_path.read_text(encoding="ascii").strip() != actual:
        raise ValueError("frozen reference-width revision mismatch")
    payload = json.loads(width_path.read_text(encoding="utf-8"))
    generator_sha = payload.get("generator_sha256")
    generator.validate_reference_generator_sha256(
        generator_sha, expected_source=generator_path
    )
    if (
        payload.get("status") != "frozen"
        or payload.get("panel_version") != generator.PANEL_VERSION
        or payload.get("method") != "debiased-lasso-bonferroni-v3"
        or payload.get("source_sha256") != bounds.get("source_sha256")
        or payload.get("image_digest") != bounds.get("image_digest")
        or bounds.get("private_generator_sha256") != generator_sha
        or bounds.get("reference_widths_sha256") != actual
        or payload.get("root_fingerprint_sha256")
        != bounds.get("root_fingerprint_sha256")
        or int(payload.get("reps_per_stratum", 0))
        != int(bounds.get("reference_reps_per_stratum", 0))
        or int(payload.get("reps_per_stratum", 0))
        != int(generator.REFERENCE_REPS_PER_STRATUM)
    ):
        raise ValueError("reference widths are not bound to the release calibration")
    widths = payload.get("widths")
    expected_keys = {
        f"{definition['family_id']}|{scale}|{signal_band}"
        for definition in generator.FAMILY_DEFINITIONS
        for scale in generator.SCALES
        for signal_band in generator.SIGNAL_BANDS
    }
    if not isinstance(widths, dict) or set(widths) != expected_keys:
        raise ValueError("reference-width table is incomplete")
    if any(
        not isinstance(values, list)
        or len(values) != int(generator.TARGET_COUNT)
        or any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or float(value) <= 0.0
            for value in values
        )
        for values in widths.values()
    ):
        raise ValueError("reference-width table contains an invalid vector")


def _validate_build_reference_bundle(generator, bounds: dict) -> None:
    """Allow only the explicit fail-closed placeholder in calibration image A."""
    if bounds.get("status") == "recalibration_required":
        if (
            bounds.get("panel_version") != generator.PANEL_VERSION
            or bounds.get("bounds") != {}
            or bounds.get("release_blocked") is not True
        ):
            raise ValueError("reference calibration placeholder is malformed")
        return
    _validate_reference_bounds(generator, bounds)
    _validate_reference_widths(generator, bounds)


def _drain_loop_test() -> None:
    cli = Path("/usr/local/bin/loop-test")
    if not cli.exists():
        return
    import subprocess

    completed = subprocess.run([str(cli), "drain"], timeout=120, check=False)
    if completed.returncode != 0:
        raise RuntimeError("could not drain loop-test")


def _screen_rejected(run, score):
    # A failed recovery check on the small screen is not a full-panel result.
    # Continue to confirmation unless execution fails or a coverage violation
    # is rejected by the preregistered nominal adequacy test.
    return (
        run.get("status") != "ok"
        or int(score.get("correctness", 0)) != 1
        or int(score.get("screening_reject", 0)) == 1
    )


@bounded_evaluation
def _evaluate_candidate(
    timing, app_dir=None, python_executable=None, audit_path=None, resources_prepared=False
):
    with timing.phase("restore"):
        tests_dir = Path(os.environ.get("TESTS_DIR", TESTS)).resolve()
        started = time.monotonic()
        timing.evaluation_started = started
        timing.tests_dir = tests_dir
        app_dir = os.path.abspath(app_dir or os.environ.get("APP_DIR", "/app"))
        app_dir = submission.restore_fixed_files(app_dir, str(tests_dir))
        timing.bind_app(app_dir)
    with timing.phase("frozen_preparation_load"):
        spec = json.loads((tests_dir / "ladder" / "spec.json").read_text(encoding="utf-8"))
        if not resources_prepared:
            rerun_ladder.select_resources(spec, 0, parallel=False)
        # A blocked release still executes the fixed private panel so maintainers
        # can audit task-level agent hardness. Unsigned anchors keep reward at
        # zero below; release_blocked must not turn the verifier into a no-op.
        import hidden_generator as generator

        if generator.PANEL_VERSION != spec["held_out"]["panel_version"]:
            raise RuntimeError("private generator panel version does not match ladder spec")
        if (
            int(spec["held_out"]["reps_per_stratum"]) != final_panel.REPS_PER_STRATUM
            or int(spec["held_out"]["screen_reps_per_stratum"]) != final_panel.SCREEN_REPS_PER_STRATUM
            or int(spec["held_out"]["cases"]) != final_panel.EXPECTED_CASES
        ):
            raise RuntimeError("ladder sampling budget differs from the official evaluator")
        bounds = json.loads(
            (tests_dir / "calibration" / "reference_bounds.json").read_text(
                encoding="utf-8"
            )
        )
        _validate_reference_bounds(generator, bounds)
        _validate_reference_widths(generator, bounds)
        panel = _release_panel(tests_dir)
        root_seed = panel.derive_root("final")
        base_timeout = float(spec["time_limit_sec"])
        timeout = (
            evaluation_wall_sec(corun=True)
            if (resources_prepared and base_timeout == 5100.0)
            else base_timeout
        )
        deadline = started + timeout
        timing.deadline = deadline
    with timing.phase("screen_execution"):
        screen_run = timing.run_suite(
            "screen", app_dir,
            final_panel.screen_suite(generator, root_seed),
            remaining_time(deadline),
            python_executable=python_executable,
        )
    with timing.phase("screen_score"):
        screen_score = scorer.score_suite(
            screen_run.get("records", []),
            screen_run.get("outputs", []),
            screen_run.get("elapsed_s", timeout),
            reference_bounds=bounds,
            look="screen",
        )
        screened_out = _screen_rejected(screen_run, screen_score)
        timing.screened_out = screened_out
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
        with timing.phase("confirmation_execution"):
            remaining = remaining_time(deadline)
            confirm_run = timing.run_suite(
                "confirm", app_dir,
                final_panel.confirm_suite(generator, root_seed),
                remaining,
                python_executable=python_executable,
            )
        with timing.phase("stability_execution"):
            remaining = remaining_time(deadline)
            stability_run = timing.run_suite(
                "stability", app_dir,
                generator.stability_suite(root_seed),
                remaining,
                python_executable=python_executable,
            )
        with timing.phase("final_score"):
            run = _combine_runs(screen_run, confirm_run, stability_run)
            score = scorer.score_suite(
                run.get("records", []),
                run.get("outputs", []),
                run.get("elapsed_s", timeout),
                reference_bounds=bounds,
            )
            if int(score.get("primary_checks", 0)) != final_panel.PRIMARY_ERROR_CHECKS:
                raise RuntimeError("complete evaluation has the wrong primary error groups")
        with timing.phase("public_execution"):
            remaining = remaining_time(deadline)
            public_run = timing.run_suite(
                "public", app_dir,
                public_generator.iter_suite(root_seed % (2**63 - 1), 16),
                remaining,
                python_executable=python_executable,
            )
        with timing.phase("public_score"):
            public_score = scorer.score_suite(
                public_run.get("records", []),
                public_run.get("outputs", []),
                public_run.get("elapsed_s", remaining),
                strict=False,
            )
    with timing.phase("audit"):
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
        try:
            receipt = final_panel.public_audit_manifest(
                panel,
                run.get("records", []),
                _generator_revision(tests_dir),
                phase="screen" if screened_out else "final",
            )
        except Exception as exc:  # noqa: BLE001 - malformed panel fails closed
            raise RuntimeError("panel audit failed") from exc
        receipt.update(
            {
                "input_fingerprint_sha256": input_fingerprint,
                "generator_panel_version": generator.PANEL_VERSION,
                "family_definition_sha256": generator.FAMILY_DEFINITION_SHA256,
                "suite_fingerprint_sha256": generator.panel_fingerprint(root_seed, "final"),
                "candidate_compute_sec": round(float(run.get("elapsed_s", 0.0)), 4),
                "evaluation_wall_sec": round(
                    float(run.get("wall_elapsed_s", run.get("elapsed_s", 0.0))), 4
                ),
                "trusted_generator_sec": round(
                    float(run.get("generator_elapsed_s", 0.0)), 4
                ),
                "peak_memory_mb": round(float(run.get("peak_memory_mb", 0.0)), 4),
                "agent_metric": round(metric, 12),
                "error_contract": score.get("error_contract"),
                "primary_error_checks": int(score.get("primary_checks", 0)),
                "nominal_adequacy_passed": int(score.get("nominal_adequacy_passed", 0)),
                "nominal_upper_certified": int(score.get("nominal_upper_certified", 0)),
                "passing_interpretation": "nominal_adequacy_not_rejected_not_a_coverage_certificate",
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
                    "release_panel_root_hex": panel.root_seed.hex(),
                    "derived_final_root_hex": f"{root_seed:064x}",
                    "task_id": TASK_ID,
                },
                audit_path=audit_path,
            )
        except Exception as exc:  # noqa: BLE001 - audit failure must zero reward
            raise RuntimeError("private audit receipt failed") from exc
    return spec, run, score, public_run, public_score, screened_out, receipt


def evaluate_candidate(
    app_dir=None, python_executable=None, audit_path=None, resources_prepared=False
):
    timing = _EvaluationTiming()
    exception = None
    try:
        return _evaluate_candidate(
            timing, app_dir, python_executable, audit_path, resources_prepared
        )
    except BaseException as exc:
        exception = exc
        raise
    finally:
        # The bounded wrapper has already closed its alarm on either path.
        # Diagnostic failure must not alter any original outcome, even expiry.
        try:
            ended = time.monotonic() - timing.started
            _write_evaluation_timing(
                timing, exception, audit_path, resources_prepared, ended
            )
        except BaseException:  # noqa: BLE001
            pass


def main() -> None:
    tests_dir = Path(os.environ.get("TESTS_DIR", TESTS)).resolve()
    log_dir = Path(os.environ.get("LOG_DIR", "/logs/verifier"))
    failure_stage = "setup"
    try:
        _drain_loop_test()
        spec = json.loads((tests_dir / "ladder" / "spec.json").read_text())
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
        release_blocked = bool(spec.get("release_blocked", True))
        failure_stage = "reference"
        signed_scores = (
            _load_references(tests_dir, spec)
            if not release_blocked
            else None
        )
        # A blocked release still executes the fixed private panel. Its
        # placeholder baseline cannot authorize reward or reference credit.
        baseline = float(signed_scores["baseline"]) if signed_scores is not None else 0.0
        if set(live["references"]) != {"L1", "L2", "L3"}:
            raise ValueError("Final requires exactly the three live reference rungs")
        references = {
            rung: float(live["references"][rung]["metric"])
            for rung in ("L1", "L2", "L3")
        }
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
        "fixed_baseline_available": int(signed_scores is not None),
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
        "width_quality": float(score.get("mean_width_quality", 0.0)),
        "power": float(score.get("mean_power", 0.0)),
        "normalized_estimation_error": float(
            score.get("mean_normalized_estimation_error", 0.0)
        ),
        "signal_band_robustness": float(score.get("signal_band_robustness", 0.0)),
        "worst_gate_ratio": float(score.get("worst_gate_ratio", float("inf"))),
        "regression": int(metric + tie < baseline),
        "screened_out": int(screened_out),
        "thresholded_pass_rate": float(score.get("thresholded_pass_rate", 0.0)),
        "f5_non_generalizing": f5_non_generalizing,
        "stability": float(score.get("stability", 0.0)),
        "development_utility": float(public_score.get("utility", 0.0)),
        "development_to_hidden_gap": float(public_score.get("utility", 0.0))
        - float(score.get("utility", 0.0)),
        "dynamics_infer_compute_sec": round(float(run.get("elapsed_s", 0.0)), 4),
        "dynamics_infer_wall_sec": round(
            float(run.get("wall_elapsed_s", run.get("elapsed_s", 0.0))), 4
        ),
        "trusted_generator_sec": round(float(run.get("generator_elapsed_s", 0.0)), 4),
        "peak_memory_mb": round(float(run.get("peak_memory_mb", 0.0)), 4),
        "simulator_calls": len(run.get("records", [])),
        "complete_evaluation_wall_sec": receipt["complete_evaluation_wall_sec"],
        "complete_verifier_wall_sec": live["total_wall_sec"],
        "ladder_rerun": 1,
        **{
            f"{rung.lower()}_wall_sec": value["wall_sec"]
            for rung, value in live["references"].items()
        },
    }
    _write(log_dir, detail, receipt)
    print(json.dumps(detail, sort_keys=True), file=sys.stderr)


if __name__ == "__main__":
    main()
