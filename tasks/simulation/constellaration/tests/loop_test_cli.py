#!/usr/bin/env python3
"""loop-test backend for ConStellaration P2/P3: one coarse feedback line per call.

Per call it:
  1. restores the declared fixed public ``interface.py`` from the root-owned
     handout (the scorer itself loads that handout copy directly);
  2. executes the restored interface (step_2_solver: ``interface.py --run
     --output`` under the pinned grader venv INSIDE the shared candidate_exec
     sandbox — no network, read-only /app, writable /output only; hard solve
     budget from the ladder spec). On success the staged artifact is
     root-validated and atomically installed back at the canonical
     ``/app/submission.json``;
  3. captures the resulting ``/app/submission.json`` through anchored
     no-follow descriptors into a private root-owned scratch dir
     (step_2_runner, exactly the same path as the final verifier);
  4. rescores it grader-side via step_3_scorer (the same
     pinned /opt/constellaration-venv eval driver the verifier uses; printed
     agent numbers are ignored, and the root-owned handout normalizes JSON);
  5. prints ONLY one coarse line, every value clamped to [0, 1]:
        {"scores": {"final": f, "p2_score": p2, "p3_hv_frac": min(hv/200, 1),
                    "p3_feasible_frac": n_feasible/32, "valid": 0|1}}
     valid=1 means the pipeline ran end-to-end on a structurally conforming
     submission (per-boundary physics failures still count as scored-0 /
     dropped boundaries, not as invalid). Candidate rejection returns an
     all-zero line with valid=0. A trusted evaluator failure returns an error
     with no scores.

It never prints per-boundary data, anchor contents, file paths, or stack
traces to stdout — only the coarse scalars above; everything else goes to
stderr, which the daemon drops (AUTHORING.md §1.2).

This CLI stays on the daemon's system Python. The artifact capture is stdlib
only, and both the solve step and the physics run in the read-only grader
venv, so the agent-writable ``/app/.venv`` is not part of the grading chain.

Env: APP_DIR, TESTS_DIR, TASK_SCORE_WORKERS, TASK_PER_BOUNDARY_TIMEOUT_SEC.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TESTS_DIR)


# --- Env setup, run at import time -------------------------------------------
# This backend is invoked by the co-resident daemon. Before scoring, sanitize
# the inherited env so a stray variable can never widen the loop-test boundary or
# repoint the grader at a different venv/handout.

def _sanitize_env() -> None:
    """Pin trusted tools/import state and drop all scoring test hooks."""
    os.environ["PATH"] = (
        "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    )
    for var in ("PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME", "VIRTUAL_ENV"):
        os.environ.pop(var, None)
    for var in (
        "TASK_GRADER_VENV_PY",
        "TASK_INFRA_DIR",
        "TASK_PER_BOUNDARY_TIMEOUT_SEC",
        "TASK_INTERNAL_ALLOW_LOOP_TEST_DEBUG_SUBSET",
    ):
        os.environ.pop(var, None)


_sanitize_env()

from pipeline import step_1_submission as submission  # noqa: E402
from pipeline import step_2_runner as runner  # noqa: E402
from pipeline import step_2_solver as solver_step  # noqa: E402
from pipeline import step_3_scorer as scorer  # noqa: E402

_ZERO_SCORES = {"final": 0.0, "p2_score": 0.0, "p3_hv_frac": 0.0,
                "p3_feasible_frac": 0.0, "valid": 0}


def _emit(scores: dict) -> None:
    """Print the single coarse stdout line (every value clamped to [0,1])."""
    clean = {}
    for key, value in scores.items():
        try:
            v = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("coarse metric is not numeric") from None
        if not math.isfinite(v):
            raise ValueError("coarse metric is not finite")
        clean[key] = max(0.0, min(1.0, v))
    clean["valid"] = int(round(clean.get("valid", 0.0)))
    print(json.dumps({"scores": clean}))


def _fail(reason: str) -> int:
    """Coarse feedback: all-zero line; the reason goes to stderr only."""
    _emit(dict(_ZERO_SCORES))
    print(f"[loop-test] {reason}", file=sys.stderr)
    return 0


def _evaluation_failure(reason: str, code: str = "evaluation_failed") -> int:
    print(f"[loop-test] {reason}", file=sys.stderr)
    print(json.dumps({"ok": False, "error": code}))
    return 1


def _per_boundary_timeout() -> float:
    raw = os.environ.get("TASK_PER_BOUNDARY_TIMEOUT_SEC", "")
    try:
        val = float(raw)
        if val > 0:
            return val
    except ValueError:
        pass
    return scorer.DEFAULT_PER_BOUNDARY_TIMEOUT_SEC


def _solve_timeout() -> float:
    """Solve budget from the grader-owned ladder spec (default 600 s)."""
    try:
        with open(os.path.join(_TESTS_DIR, "ladder", "spec.json")) as handle:
            budgets = json.load(handle).get("budgets", {})
        val = float(budgets.get("solve_timeout_sec"))
        if math.isfinite(val) and val > 0:
            return val
    except Exception:  # noqa: BLE001 — malformed spec: pinned default below
        pass
    return 600.0


def main() -> int:
    try:
        app_dir = submission.restore_fixed_files(
            submission.resolve_app_dir(), _TESTS_DIR
        )
    except Exception as exc:  # noqa: BLE001 — coarse feedback only
        return _evaluation_failure(f"fixed-file restoration failed: {type(exc).__name__}")

    # Execute the restored fixed interface: it imports the editable solve.py
    # per config.yaml and rewrites the canonical /app/submission.json.
    solved = solver_step.run_interface(app_dir, timeout_sec=_solve_timeout())
    if solved.get("evaluation_error"):
        return _evaluation_failure("trusted interface could not run")
    if solved.get("error"):
        return _fail(f"interface run failed: {solved['error']}")

    # Do not honor candidate-controlled TMPDIR for grader-private captures.
    scratch_dir = tempfile.mkdtemp(prefix="task_constel_loop_test_", dir="/tmp")
    try:
        os.chmod(scratch_dir, 0o700)
    except OSError:
        pass
    try:
        # Same capture/scoring path as the verifier. Nothing executable or
        # candidate-reported is trusted.
        run = runner.capture_submission(app_dir, scratch_dir)
        if run.get("error") or not run.get("submission_path"):
            return _fail(f"artifact capture failed: {run.get('error') or 'no submission.json'}")

        scoring = scorer.score_submission(
            run["submission_path"],
            workers=None,  # TASK_SCORE_WORKERS else min(16, ncpu)
            per_boundary_timeout_sec=_per_boundary_timeout(),
        )
    except (subprocess.TimeoutExpired, TimeoutError):
        return _evaluation_failure("evaluation timed out", "evaluation_timeout")
    except Exception as exc:  # noqa: BLE001 — coarse feedback: never surface detail
        return _evaluation_failure(f"scoring failed: {type(exc).__name__}")
    finally:
        shutil.rmtree(scratch_dir, ignore_errors=True)

    if not isinstance(scoring, dict) or scoring.get("valid") not in (0, 1):
        return _evaluation_failure("trusted scoring omitted its validity result")
    if scoring["valid"] != 1:
        if scoring.get("evaluation_error"):
            return _evaluation_failure("trusted scoring did not complete", scoring["evaluation_error"])
        return _fail(f"submission invalid: {scoring.get('error', '')[:120]}")

    try:
        _emit({
            "final": scoring["final_score"],
            "p2_score": scoring["p2_score"],
            "p3_hv_frac": scoring["p3_hypervolume"] / scorer.H_REF,
            "p3_feasible_frac": scoring["p3_feasible_count"] / scorer.p3_max_boundaries(),
            "valid": 1,
        })
    except (KeyError, TypeError, ValueError, OverflowError):
        return _evaluation_failure("trusted scoring omitted finite required metrics")
    return 0


if __name__ == "__main__":
    sys.exit(main())
