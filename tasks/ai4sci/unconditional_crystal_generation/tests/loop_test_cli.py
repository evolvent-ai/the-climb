#!/usr/bin/env python3
"""Root-side full-panel effective_novel_prototypes (N_eff) feedback oracle.

The oracle restores the fixed public interface, samples the agent's current
``/app/model`` checkpoint on five fresh hidden seeds, and evaluates all five
1,024-slot batches through the final verifier's generation, joint relaxation,
and prototype/coverage aggregation pipeline against the public MP-20 ``val``
split (withheld ``test`` stays verifier-only). It returns minimal feedback::

    {"scores": {"crystal_generation": <full-panel N_eff in [0, 5120]>,
                "correctness": <0 or 1>,
                "rmsd_mean": <mean raw-to-relaxed RMSD, Angstrom (when finite)>}}

The headline score uses the exact same smooth ``effective_novel_prototypes``
formula as ``verify.py`` (against ``val`` instead of hidden ``test``), without
mapping onto the ladder and without leaking sub-metrics. It never retrains.
Missing or malformed agent slots remain zero in the fixed 5,120 denominator.
A generation/source failure is agent attributable and returns scientific zero.
A missing/corrupt grader asset or scorer-wide failure emits only
``{"infrastructure_error": true}``.
"""
from __future__ import annotations

import json
import math
import os
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import zlib

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TESTS_DIR)


# --- Pre-import setup -------------------------------------------------------

def _sanitize_env() -> None:
    """Remove caller-controlled overrides before loading trusted modules."""
    if os.environ.get("TASK_INTERNAL_ALLOW_LOOP_TEST_DEBUG_SUBSET", "0") != "1":
        for var in (
            "TASK_DEBUG_ALLOW_SUBSET",
            "TASK_SAMPLES_OVERRIDE",
            "TASK_RETRAIN_BUDGET_OVERRIDE_SEC",
            "TEST_N_SAMPLES",
        ):
            os.environ.pop(var, None)
    for var in (
        "FIXED_FILES_JSON",
        "HANDOUT_DIR",
        "TASK_INTERNAL_FIXED_FILES_JSON",
        "TASK_INTERNAL_HANDOUT_DIR",
        "TASK_LOOP_TEST_MODEL_DIR",
    ):
        os.environ.pop(var, None)


def _reexec_under_prebuilt_venv() -> None:
    """Use the frozen grader interpreter when the image provides it."""
    if os.environ.get("TASK_ORACLE_REEXEC") == "1":
        return
    venv_py = os.path.join(
        os.environ.get("TASK_PREBUILT_VENV", "/opt/crystalgen-sun-venv"),
        "bin",
        "python",
    )
    if not (os.path.isfile(venv_py) and os.access(venv_py, os.X_OK)):
        return
    if os.path.realpath(venv_py) == os.path.realpath(sys.executable):
        return
    os.environ["TASK_ORACLE_REEXEC"] = "1"
    os.execv(venv_py, [venv_py, "-I", os.path.abspath(__file__)])


_sanitize_env()
_reexec_under_prebuilt_venv()

from pipeline import step_1_submission as submission  # noqa: E402
from pipeline import step_2_runner as runner  # noqa: E402
from pipeline import step_3_scorer as scorer  # noqa: E402
from pipeline import supervisor  # noqa: E402

_DOMAIN = "crystal_generation"
_MODEL_DIR = "/app/model"
_MAX_CHECKPOINT_BYTES = 8 * 1024 * 1024 * 1024
_MAX_CHECKPOINT_FILES = 20_000


class InfrastructureFailure(RuntimeError):
    """Trusted evaluator failure that must not become an agent scientific zero."""


def _load_spec(tests_dir: str) -> dict:
    import verify

    # Rung receipts sign the historical scientific spec byte-for-byte. Keep
    # its embedded old feedback settings as provenance; runtime feedback is
    # configured separately and inherits the final headline without shrinking it.
    spec = dict(verify._load_spec(tests_dir))
    with open(os.path.join(tests_dir, "loop_test_config.json")) as handle:
        loop_test = json.load(handle)
    if not isinstance(loop_test, dict):
        raise InfrastructureFailure("loop_test contract missing")
    if loop_test.get("enabled") is not True:
        raise InfrastructureFailure("loop_test is disabled pending calibration")
    if (loop_test.get("schema") != "task.crystalgen_sun.loop_test.v3"
            or loop_test.get("mode") != "full_current_checkpoint_panel"
            or loop_test.get("same_evaluator_as_final") is not True
            or loop_test.get("same_score_as_final") is not True
            or loop_test.get("coverage_split") != "val"
            or loop_test.get("fresh_generation_seed") is not True
            or loop_test.get("retrain") is not False):
        raise InfrastructureFailure("loop_test full-panel contract mismatch")
    spec["loop_test"] = loop_test
    _call_deadline(spec, 0.0)  # Validate the operational budget before staging.
    return spec


def _call_deadline(spec: dict, started: float) -> float:
    try:
        timeouts = spec["loop_test"]["timeouts"]
        total = int(timeouts["daemon_hard_timeout_sec"])
        reserve = int(timeouts["cleanup_reserve_sec"])
        generation = int(spec["per_artifact_generate_timeout_sec"])
        scoring = int(spec["per_artifact_score_timeout_sec"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise InfrastructureFailure("invalid loop_test deadline") from exc
    if not 0 < reserve < total or generation <= 0 or scoring <= 0:
        raise InfrastructureFailure("invalid loop_test deadline")
    return started + total - reserve


def _preflight_assets(spec: dict, tests_dir: str) -> tuple[str, str, str]:
    """Run the final verifier's exact asset/runtime attestation."""
    # Imported lazily so module-level tests do not need the whole verifier path.
    import verify

    relaxer_cfg = spec.get("relaxer", {})
    relaxer_path = str(relaxer_cfg.get("weights_path_in_image", ""))
    ref_path = scorer.resolve_reference_path()
    coverage_cache_path = scorer.resolve_coverage_cache_path()
    if not relaxer_path or not os.path.isfile(relaxer_path):
        raise InfrastructureFailure("frozen relaxer missing")
    if not ref_path or not os.path.isfile(ref_path):
        raise InfrastructureFailure("fixed MP2020 reference missing")
    if not coverage_cache_path or not os.path.isfile(coverage_cache_path):
        raise InfrastructureFailure("coverage pool cache missing")
    try:
        verify._verify_assets(
            spec,
            tests_dir,
            ref_path,
            relaxer_path,
            coverage_cache_path=coverage_cache_path,
            run_healthcheck=False,
        )
    except Exception as exc:  # noqa: BLE001 - converted to a non-scientific result
        raise InfrastructureFailure("grader asset preflight failed") from exc
    return ref_path, relaxer_path, coverage_cache_path


def _agent_zero() -> float:
    return 0.0


def _preflight_candidate_execution(deadline: float) -> None:
    """Attribute a broken executor to infrastructure before running source.

    A trusted no-op uses the same executor and interpreter as generation.
    Otherwise a denied namespace launch looks like five candidate failures
    and incorrectly produces a successful scientific zero.
    """
    timeout = min(30.0, deadline - time.monotonic())
    if timeout <= 0:
        raise InfrastructureFailure("loop_test wall exhausted before executor preflight")
    try:
        python = runner._venv_python()
        if not python:
            raise OSError("frozen candidate interpreter unavailable")
        with tempfile.TemporaryDirectory(
            prefix="loop_test_executor_probe_", dir=runner.candidate_scratch_parent()
        ) as scratch:
            os.chmod(scratch, 0o755)
            artifact = os.path.join(scratch, "source")
            output = os.path.join(scratch, "output")
            os.mkdir(artifact, mode=0o755)
            process = runner._candidate_exec().run(
                [python, "-I", "-c", "pass"],
                artifact_dir=artifact,
                output_dir=output,
                venv_dir=os.path.dirname(os.path.dirname(python)),
                env=runner._child_env(),
                timeout=timeout,
            )
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        raise InfrastructureFailure("candidate executor preflight failed") from exc
    if process.returncode != 0:
        detail = (process.stderr or b"").decode("utf-8", "replace")[-500:].strip()
        raise InfrastructureFailure(
            f"candidate executor unavailable (exit {process.returncode}): {detail}"
        )


def _stage_checkpoint(source: str, target: str) -> None:
    """Copy an agent checkpoint without following links or special files."""

    source = os.path.abspath(source)
    target = os.path.abspath(target)
    if not os.path.isdir(source) or os.path.islink(source):
        raise ValueError("checkpoint directory is missing or unsafe")
    os.makedirs(target, mode=0o755)
    total_bytes = 0
    total_files = 0
    for current, directories, files in os.walk(
        source, topdown=True, followlinks=False
    ):
        relative = os.path.relpath(current, source)
        destination = target if relative == "." else os.path.join(target, relative)
        os.makedirs(destination, mode=0o755, exist_ok=True)
        kept = []
        for name in sorted(directories):
            path = os.path.join(current, name)
            info = os.lstat(path)
            if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
                raise ValueError("checkpoint contains an unsafe directory")
            kept.append(name)
        directories[:] = kept
        for name in sorted(files):
            path = os.path.join(current, name)
            info = os.lstat(path)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("checkpoint contains a non-regular file")
            total_files += 1
            total_bytes += int(info.st_size)
            if (
                total_files > _MAX_CHECKPOINT_FILES
                or total_bytes > _MAX_CHECKPOINT_BYTES
            ):
                raise ValueError("checkpoint exceeds the loop_test staging cap")
            output = os.path.join(destination, name)
            shutil.copyfile(path, output)
            os.chmod(output, 0o444)
    for current, directories, _files in os.walk(target):
        os.chmod(current, 0o555)
        for name in directories:
            os.chmod(os.path.join(current, name), 0o555)


def _score_current_checkpoint(
    app_dir: str,
    tests_dir: str,
    spec: dict,
    ref_path: str,
    relaxer_path: str,
    *,
    coverage_cache_path: str = "",
    deadline: float | None = None,
) -> tuple[float, dict]:
    """Score the current checkpoint with the final full-panel protocol."""
    import verify

    started = time.monotonic()
    if deadline is None:
        deadline = _call_deadline(spec, started)
    n = int(spec["headline"]["samples_per_seed"])
    seed_count = int(spec["headline"]["generation_seeds_per_verify"])
    hidden_seed = secrets.randbits(63)
    generation_seeds = [
        (hidden_seed ^ zlib.crc32(f"headline:agent:{index}".encode())) & 0x7FFFFFFF
        for index in range(seed_count)
    ]
    model_dir = os.path.join(os.path.abspath(app_dir), "model")
    # The public contract names /app/model as the checkpoint selected for
    # feedback.  Agent-controlled environment variables cannot redirect it.
    if os.path.realpath(model_dir) != os.path.realpath(_MODEL_DIR):
        # Local unit/smoke tests may use a temporary APP_DIR; formal runs are
        # always /app.  Do not weaken the production binding.
        if os.path.abspath(app_dir) == "/app":
            raise InfrastructureFailure("unexpected formal model path")

    # Formal loop_test always scores /app and therefore uses the image-provided
    # verifier workspace. Unit tests use a temporary app and stub generation.
    if os.path.abspath(app_dir) == "/app":
        try:
            candidate_parent = runner.candidate_scratch_parent()
        except RuntimeError as exc:
            raise InfrastructureFailure(str(exc)) from exc
    else:
        candidate_parent = None
    with tempfile.TemporaryDirectory(
        prefix="loop_test_crystalgen_", dir=candidate_parent
    ) as scratch:
        os.chmod(scratch, 0o755)
        staged_app = os.path.join(scratch, "source")
        staged_model = os.path.join(scratch, "model")
        out_dir = os.path.join(scratch, "generated")
        try:
            submission.stage_clean_source(app_dir, staged_app)
            _stage_checkpoint(model_dir, staged_model)
        except (OSError, ValueError):
            return _agent_zero(), {"correctness": 0}

        secret_paths = [
            app_dir,
            os.environ.get("TASK_INPUTS_DIR", "/inputs"),
            tests_dir,
            os.environ.get("TASK_SOCK", "/run/task/loop-test.sock"),
        ]
        try:
            with verify._root_private_paths(secret_paths):
                generation_started = time.monotonic()
                panel = verify._run_headline_panel(
                    generation_seeds, staged_app=staged_app, model_dir=staged_model,
                    out_dir=out_dir, n_requested=n, spec=spec,
                    tests_dir=tests_dir, ref_path=ref_path, relaxer_path=relaxer_path,
                    deadline=deadline,
                    coverage_cache_path=coverage_cache_path,
                    coverage_split="val",
                )
        except RuntimeError as exc:
            raise InfrastructureFailure(
                "candidate privacy boundary or panel execution failed"
            ) from exc
        supervisor.phase("finalization")
        print("[loop_test] phase_wall_sec=" + json.dumps({
            "staging": generation_started - started,
            "training": 0.0,
            "generation": panel.generation_elapsed_sec,
            "scoring": panel.scoring_elapsed_sec,
        }), file=sys.stderr)
        print("[loop_test] seed_wall_sum_sec=" + json.dumps({
            "generation": panel.generation_seed_wall_sum_sec,
            "scoring": panel.scoring_seed_wall_sum_sec,
        }), file=sys.stderr)
        try:
            value, metrics = verify._score_headline_panel(panel, n, seed_count)
        except verify.ScoringInfrastructureFailure as exc:
            raise InfrastructureFailure(str(exc)) from exc
        if int(metrics.get("correctness", 0)) != 1:
            print(
                f"[loop_test] scoring did not complete: "
                f"{str(metrics.get('error', ''))[:160]}",
                file=sys.stderr,
            )
            return _agent_zero(), {"correctness": 0}
        diag = {"correctness": 1}
        diag.update(_rmsd_stats(metrics))
        return value, diag


def _rmsd_stats(metrics: dict) -> dict:
    """Return ONLY finite ``rmsd_mean`` (minimal feedback contract; zero pool leakage)."""
    stats = {}
    try:
        value = float(metrics.get("rmsd_mean"))
    except (TypeError, ValueError):
        return stats
    if math.isfinite(value):
        stats["rmsd_mean"] = value
    return stats


def _print_agent_score(value: float, diagnostics: dict | None = None) -> None:
    import verify

    diag = diagnostics or {}
    correctness = 1 if int(diag.get("correctness", 0)) == 1 else 0
    scores: dict[str, float | int] = {
        _DOMAIN: verify._quantize_score(value if correctness else 0.0),
        "correctness": correctness,
    }
    if "rmsd_mean" in diag:
        try:
            rmsd_val = float(diag["rmsd_mean"])
        except (TypeError, ValueError):
            rmsd_val = float("nan")
        if math.isfinite(rmsd_val):
            scores["rmsd_mean"] = verify._quantize_score(rmsd_val)
    print(json.dumps({"scores": scores}))


def _print_infrastructure_failure() -> None:
    # Deliberately omit all details and scientific scalars from stdout.
    print(json.dumps({"infrastructure_error": True}))


def main(*, deadline: float | None = None) -> int:
    started = time.monotonic()
    tests_dir = os.environ.get("TESTS_DIR", _TESTS_DIR)
    try:
        spec = _load_spec(tests_dir)
        if deadline is None:
            deadline = _call_deadline(spec, started)
        assets = _preflight_assets(spec, tests_dir)
        if len(assets) == 3:
            ref_path, relaxer_path, coverage_cache_path = assets
        else:
            ref_path, relaxer_path = assets
            coverage_cache_path = ""
        _preflight_candidate_execution(deadline)
        print(f"[loop_test] preflight_wall_sec={time.monotonic() - started:.3f}", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - trusted setup never blames agent
        _print_infrastructure_failure()
        print(f"[loop_test] infrastructure preflight failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 0

    try:
        app_dir = submission.restore_fixed_files(
            os.environ.get("APP_DIR", "/app"), tests_dir
        )
    except submission.SubmissionError as exc:
        _print_agent_score(_agent_zero())
        print(f"[loop_test] source restore failed: {exc}", file=sys.stderr)
        return 0
    except Exception as exc:  # noqa: BLE001 - trusted restore failure
        _print_infrastructure_failure()
        print(f"[loop_test] fixed-file restore failed: {type(exc).__name__}", file=sys.stderr)
        return 0

    gate_error = submission.check_submission(app_dir)
    if gate_error:
        _print_agent_score(_agent_zero())
        print(f"[loop_test] source gate failed: {gate_error[:120]}", file=sys.stderr)
        return 0

    try:
        value, diagnostics = _score_current_checkpoint(
            app_dir,
            tests_dir,
            spec,
            ref_path,
            relaxer_path,
            coverage_cache_path=coverage_cache_path,
            deadline=deadline,
        )
    except InfrastructureFailure as exc:
        _print_infrastructure_failure()
        print(f"[loop_test] infrastructure scoring failure: {exc}", file=sys.stderr)
        return 0
    except Exception as exc:  # root-side unexpected failure is infrastructure
        _print_infrastructure_failure()
        print(f"[loop_test] infrastructure scoring failure: {type(exc).__name__}", file=sys.stderr)
        return 0

    _print_agent_score(value, diagnostics)
    return 0


_ABANDONED_SCRATCH = (
    ("candidate", "loop_test_crystalgen_"),
    ("candidate", "loop_test_executor_probe_"),
    ("temp", "task_sun_mlff_"),
    ("temp", "task_candidate_output_"),
)


def _remove_abandoned_scratch() -> None:
    """Delete scratch trees that a killed call could not remove itself.

    A killed call's worker and scoring processes exit with their parent, but
    their context managers never run, so the staged model, the decompressed
    reference copies and the executor staging remain. The daemon runs one call
    at a time, and this runs only before this call starts its worker or after
    every process of the call has been reaped, so no live process uses them.
    """
    if os.geteuid() != 0:
        return
    try:
        candidate = runner.candidate_scratch_parent()
    except RuntimeError:
        candidate = None
    parents = {"candidate": candidate, "temp": tempfile.gettempdir()}
    for key, prefix in _ABANDONED_SCRATCH:
        parent = parents[key]
        if not parent:
            continue
        try:
            names = os.listdir(parent)
        except OSError:
            continue
        for name in names:
            path = os.path.join(parent, name)
            try:
                info = os.lstat(path)
            except OSError:
                continue
            # Executor staging belongs to the candidate account, the rest to
            # root. lstat never treats a symlink as a directory.
            if name.startswith(prefix) and stat.S_ISDIR(info.st_mode):
                shutil.rmtree(path, ignore_errors=True)


def supervised_main() -> int:
    import verify

    try:
        tests_dir = os.environ.get("TESTS_DIR", _TESTS_DIR)
        spec = _load_spec(tests_dir)
        work_sec = _call_deadline(spec, 0.0)
        _remove_abandoned_scratch()
        # The surviving parent must restore these modes after a forced kill;
        # a child's context-manager finally cannot run after SIGKILL.
        with verify._root_private_paths([
            os.environ.get("APP_DIR", "/app"),
            os.environ.get("TASK_INPUTS_DIR", "/inputs"),
            tests_dir,
            os.environ.get("TASK_SOCK", "/run/task/loop-test.sock"),
        ]):
            outcome = supervisor.run(
                lambda deadline: main(deadline=deadline), work_sec=work_sec,
            )
        if not outcome.remaining_pids:
            # A deadline kill leaves the same trees as a cancelled call.
            _remove_abandoned_scratch()
        if outcome.status == "exited" and outcome.returncode == 0:
            # Hold stdout until cleanup succeeds: exactly one result, even if
            # the child printed a score and then stalled during shutdown.
            payload = json.loads(outcome.stdout)
            if not isinstance(payload, dict) or not (
                isinstance(payload.get("scores"), dict)
                or payload.get("infrastructure_error") is True
            ):
                raise InfrastructureFailure("loop_test child omitted its result")
            print(json.dumps(payload))
        elif outcome.status == "timeout" and outcome.phase in supervisor.CANDIDATE_PHASES:
            _print_agent_score(_agent_zero())
            print(f"[loop_test] total deadline exhausted during {outcome.phase}", file=sys.stderr)
        else:
            raise InfrastructureFailure(
                f"loop_test {outcome.status} during {outcome.phase}; "
                f"exit={outcome.returncode}; remaining_pids={outcome.remaining_pids}"
            )
    except Exception as exc:
        _print_infrastructure_failure()
        print(f"[loop_test] supervision failure: {type(exc).__name__}: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(supervised_main())
