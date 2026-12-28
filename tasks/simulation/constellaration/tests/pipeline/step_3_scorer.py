#!/usr/bin/env python3
"""Grader-owned scoring core for the ConStellaration P2/P3 task.

Lives under tests/pipeline/, import-closed against the agent tree: this module
imports ONLY the standard library, never anything from /app and never
constellaration itself. The physics evaluation runs in a SUBPROCESS under the
pinned grader venv (/opt/constellaration-venv), so the verifier process stays
stdlib-pure and the agent-writable /app/.venv can never influence scoring.

Both verify.py (final grading) and loop_test_cli.py (mid-run feedback) call
``score_submission()`` — one scoring implementation, two output granularities.

What it scores:
  * P2: ``problems.SimpleToBuildQIStellarator().evaluate(b).score`` for the
    single ``p2_boundary``.
  * P3: hypervolume of the ``p3_boundaries`` set (<= 32) for
    ``problems.MHDStableQIStellarator``. The official ``evaluate(list)`` runs
    the per-boundary forward models SERIALLY; we decompose it into the
    equivalent "per-boundary forward_model -> official ``_score(metrics)``
    aggregation" so boundaries can run in parallel and a raising/hanging
    boundary is DROPPED from the set instead of crashing the whole evaluation.
    Equivalence to the official whole-set ``evaluate`` was verified locally on
    anchor boundaries to < 1e-9 (metrics round-trip via pydantic JSON is exact
    for float64).
  * final_score = 0.5 * p2_score + 0.5 * min(p3_hypervolume / 200.0, 1.0)

Robustness rules (all fail-closed): a broken grader venv (interpreter absent,
or constellaration fails to IMPORT in a worker), an unreadable / malformed /
symlinked / oversized submission.json, a handout shape-gate rejection, or
p3_boundaries longer than 32 (no silent truncation) all return the all-zero
metrics dict with valid=0.  A per-boundary exception or wall-clock timeout is
a property of the SUBMISSION, not a grader failure: that boundary scores 0
(P2) / is dropped from the set and counted (P3), and valid stays 1.

Parallelism: one driver subprocess (score_driver.py) under the grader venv;
inside it, one spawn-context multiprocessing.Process per boundary
(maxtasksperchild=1 by construction), at most ``workers`` alive at once,
OMP/BLAS pinned to 1 thread, and a hard per-boundary kill (SIGTERM then
SIGKILL) at the deadline.

Test hooks (used by maintainer checks; loop_test_cli and verify.py sanitize
the interpreter override away before authoritative scoring):
  TASK_GRADER_VENV_PY  -> overrides the grader venv interpreter path
  TASK_SCORE_WORKERS   -> worker count (legit runtime knob, default min(16,ncpu))
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import stat
import subprocess
import sys
import tempfile
import time
from functools import cache
from pathlib import Path

# The pinned, root-owned, read-only grader venv baked into the image. The
# TASK_GRADER_VENV_PY env override exists for local self-tests against a dev
# venv carrying the same pinned constellaration checkout.
GRADER_VENV_PY_DEFAULT = "/opt/constellaration-venv/bin/python"

# P3 hypervolume normalization constant (task contract: H_ref = 200, pinned).
H_REF = 200.0

# Per-boundary wall-clock cap. One vmecpp forward evaluation takes ~2min on the
# task hardware, but anchor-grade boundaries measured 300-900s single-core in
# the pinned image (P2 anchor: 342s); 1800s covers that tail with ~2x margin
# without letting a true hang eat the verifier budget (33 boundaries /
# 16 workers => worst realistic wave pattern stays under the call-level caps).
DEFAULT_PER_BOUNDARY_TIMEOUT_SEC = 1800.0

# Root-owned handout interface copy. Never load shape logic from /app: the public
# /app/interface.py is only an agent convenience and is editable in practice.
TRUSTED_INTERFACE_PATH = (
    Path(__file__).resolve().parents[1] / "_handout" / "interface.py"
)


def grader_python() -> str:
    """The grader venv interpreter (env-overridable test hook)."""
    return os.environ.get("TASK_GRADER_VENV_PY", GRADER_VENV_PY_DEFAULT)


def default_workers() -> int:
    """TASK_SCORE_WORKERS override, else min(16, ncpu)."""
    raw = os.environ.get("TASK_SCORE_WORKERS", "")
    try:
        n = int(raw)
        if n >= 1:
            return n
    except ValueError:
        pass
    return max(1, min(16, os.cpu_count() or 1))


# --- the eval driver (score_driver.py, runs under the GRADER venv) ----------
# A real root-owned grader module staged beside this file; executed as
#   <grader_python> [-I] score_driver.py spec.json out.json
# spec.json: {"tasks": [{"id", "kind": "p2"|"p3", "boundary": {...}}, ...],
#             "workers": int, "per_boundary_timeout_sec": float,
#             "scratch_dir": str}
# out.json:  {"results": {id: {...}}, "p3_hypervolume": float,
#             "p3_feasible_count": int, "p3_evaluated_count": int,
#             "driver_error": str}
# One spawn Process per boundary (fresh interpreter, one task per child ==
# maxtasksperchild=1), per-boundary deadline enforced with terminate/kill.
_DRIVER_PATH = str(Path(__file__).resolve().with_name("score_driver.py"))


# --- fail-closed metrics scaffolding ----------------------------------------

def _zero_metrics(error: str = "") -> dict:
    """The all-zero metrics dict every failure path returns (no None values)."""
    return {
        "valid": 0,
        "error": error,
        "final_score": 0.0,
        "p2_score": 0.0,
        "p2_valid": 0,
        "p3_hypervolume": 0.0,
        "p3_feasible_count": 0,
        "p3_evaluated_count": 0,
        "p3_submitted_count": 0,
        "p3_failed_count": 0,
        "p3_valid": 0,
        "over_budget": 0,
        "scoring_wall_sec": 0.0,
        "p2_diag": {"status": "missing", "error": error},
        "p3_diag": [],
    }


def _evaluation_failure(error: str, code: str = "evaluation_failed") -> dict:
    return dict(_zero_metrics(error), evaluation_error=code)


def _clamp01(x: float) -> float:
    if not math.isfinite(x):
        return 0.0
    return max(0.0, min(1.0, x))


def final_score(p2_score: float, p3_hypervolume: float) -> float:
    """final = 0.5*p2 + 0.5*min(hv/H_REF, 1) — the one scoring formula."""
    return 0.5 * _clamp01(p2_score) + 0.5 * _clamp01(p3_hypervolume / H_REF)


def _finite_p2_values(result: dict) -> tuple[dict[str, float] | None, str]:
    """Validate the three scalar values returned by the P2 oracle.

    The subprocess checks these before serialization, but the stdlib JSON
    decoder accepts ``NaN``/``Infinity`` by default.  Rechecking at the trust
    boundary keeps a malformed/corrupt driver result from turning a boundary
    into a valid score or leaking non-finite diagnostics upstream.
    """
    values = {}
    for name in ("score", "objective", "feasibility"):
        raw = result.get(name)
        if isinstance(raw, bool):
            return None, f"invalid P2 evaluation result: {name} is not numeric"
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            return None, f"invalid P2 evaluation result: {name} is not numeric"
        if not math.isfinite(value):
            return None, f"non-finite P2 evaluation result: {name}"
        values[name] = value
    return values, ""


def _reject_json_constant(token: str):
    raise ValueError(f"non-finite JSON constant: {token}")


def _strict_json_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON object key: {key}")
        obj[key] = value
    return obj


def _strict_json_load_file(path: str):
    """Load trusted-driver JSON without Python's NaN/duplicate-key extensions."""
    with open(path, encoding="utf-8") as f:
        return json.load(
            f,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_strict_json_object,
        )


def _finite_driver_number(value, where: str) -> tuple[float | None, str]:
    # json.load() produces only int/float for JSON numbers.  Do not coerce
    # numeric-looking strings at this trust boundary: a trusted driver that
    # changes its wire schema is corrupt and must fail closed.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, f"{where} is not a JSON number"
    try:
        parsed = float(value)
    except (OverflowError, ValueError):
        # JSON integers are arbitrary precision.  A corrupt driver file can
        # therefore contain a syntactically valid integer outside float64's
        # range; validation must fail closed instead of escaping score_submission.
        return None, f"{where} is outside the finite float range"
    if not math.isfinite(parsed):
        return None, f"{where} is non-finite"
    return parsed, ""


def _driver_count(value, where: str) -> tuple[int | None, str]:
    if type(value) is not int:
        return None, f"{where} is not an integer"
    if value < 0:
        return None, f"{where} is negative"
    return value, ""


def _validate_driver_output(driver_out, tasks: list[dict]) -> tuple[dict | None, str]:
    """Shape/finiteness gate on the eval-driver output we spawned ourselves.

    The driver is grader-owned root code, not an adversary; these checks only
    guarantee the metrics dict can be built safely (expected envelope, finite
    JSON-clean numbers where they flow into results/diagnostics).  A physics
    exception/non-finite value already encoded as ``ok=false`` is a
    boundary-level failure; a malformed envelope or a reported driver_error is
    a grader integrity failure and makes the whole score invalid.
    """
    if not isinstance(driver_out, dict):
        return None, "root is not an object"
    required = {
        "results",
        "p3_hypervolume",
        "p3_feasible_count",
        "p3_evaluated_count",
        "driver_error",
    }
    missing = sorted(required - set(driver_out))
    if missing:
        return None, f"missing fields: {', '.join(missing)}"
    if not isinstance(driver_out["driver_error"], str):
        return None, "driver_error is not a string"
    if driver_out["driver_error"]:
        return None, f"driver reported: {driver_out['driver_error'][:240]}"

    results = driver_out["results"]
    if not isinstance(results, dict):
        return None, "results is not an object"
    expected_ids = {task["id"] for task in tasks}
    actual_ids = set(results)
    if actual_ids != expected_ids:
        missing_ids = sorted(expected_ids - actual_ids)
        extra_ids = sorted(actual_ids - expected_ids)
        details = []
        if missing_ids:
            details.append(f"missing result ids {missing_ids}")
        if extra_ids:
            details.append(f"unexpected result ids {extra_ids}")
        return None, "; ".join(details)

    for task in tasks:
        tid = task["id"]
        result = results[tid]
        if not isinstance(result, dict):
            return None, f"result {tid} is not an object"
        if type(result.get("ok")) is not bool:
            return None, f"result {tid}.ok is not bool"
        if task["kind"] != "p3" or not result["ok"]:
            continue
        # Successful P3 diagnostics flow verbatim into p3_diag; their shape/
        # finiteness is what keeps the returned dict JSON-clean (allow_nan=False).
        if type(result.get("feasible")) is not bool:
            return None, f"result {tid}.feasible is not bool"
        _, error = _finite_driver_number(
            result.get("feasibility"), f"result {tid}.feasibility"
        )
        if error:
            return None, error
        objectives = result.get("objectives")
        if not isinstance(objectives, list) or len(objectives) != 2:
            return None, f"result {tid}.objectives is not a two-objective list"
        for objective_index, row in enumerate(objectives):
            if not isinstance(row, list) or len(row) != 2:
                return None, (
                    f"result {tid}.objectives[{objective_index}] "
                    "is not a value/direction pair"
                )
            _, error = _finite_driver_number(
                row[0], f"result {tid}.objectives[{objective_index}].value"
            )
            if error:
                return None, error
            if type(row[1]) is not bool:
                return None, (
                    f"result {tid}.objectives[{objective_index}].direction "
                    "is not bool"
                )

    for count_field in ("p3_evaluated_count", "p3_feasible_count"):
        _, error = _driver_count(driver_out[count_field], count_field)
        if error:
            return None, error
    hypervolume, error = _finite_driver_number(
        driver_out["p3_hypervolume"], "p3_hypervolume"
    )
    if error:
        return None, error
    if hypervolume < 0.0:
        return None, "p3_hypervolume is negative"

    validated = dict(driver_out)
    validated["p3_hypervolume"] = hypervolume
    return validated, ""


# --- trusted submission validation ------------------------------------------

@cache
def _trusted_interface():
    """Load the root-owned handout shape contract by its grader-relative path."""
    path = TRUSTED_INTERFACE_PATH
    spec = importlib.util.spec_from_file_location(
        "_task_constellaration_trusted_interface", path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load trusted interface at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def p3_max_boundaries() -> int:
    """Public P3 capacity from the grader-owned handout contract."""
    value = int(_trusted_interface().MAX_P3_BOUNDARIES)
    if value < 1:
        raise RuntimeError("trusted P3 boundary cap must be positive")
    return value


def _trusted_normalize_submission(submission) -> tuple[dict | None, str]:
    """Reapply the fixed all-or-nothing contract to captured candidate JSON."""
    if not isinstance(submission, dict):
        return None, "submission.json is not an object"
    try:
        interface = _trusted_interface()
        normalized = interface.normalize_submission(submission)
    except Exception as exc:  # malformed candidate or broken trusted handout
        return None, f"trusted shape gate: {type(exc).__name__}: {exc}"[:500]
    return normalized, ""


def _trusted_submission_byte_limit() -> int:
    value = int(_trusted_interface().MAX_NORMALIZED_SUBMISSION_BYTES)
    if value < 1:
        raise RuntimeError("trusted submission byte cap must be positive")
    return value


def _read_bounded_submission(path: str) -> tuple[object | None, str]:
    """Read a bounded regular JSON artifact without following a final symlink."""
    try:
        initial_stat = os.lstat(path)
        if not stat.S_ISREG(initial_stat.st_mode):
            return None, "submission.json is not a regular file"
        byte_limit = _trusted_submission_byte_limit()
        if initial_stat.st_size > byte_limit:
            return None, f"submission.json exceeds the {byte_limit}-byte public cap"
    except OSError as exc:
        return None, f"submission.json unreadable: {exc!r}"[:300]
    except Exception as exc:
        return None, f"trusted shape gate unavailable: {exc!r}"[:300]

    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd: int | None = None
    try:
        fd = os.open(path, flags)
        opened_stat = os.fstat(fd)
        if not stat.S_ISREG(opened_stat.st_mode):
            return None, "submission.json changed to a non-regular file"
        if opened_stat.st_size > byte_limit:
            return None, f"submission.json exceeds the {byte_limit}-byte public cap"
        with os.fdopen(fd, "rb") as f:
            fd = None
            raw = f.read(byte_limit + 1)
        if len(raw) > byte_limit:
            return None, f"submission.json exceeds the {byte_limit}-byte public cap"
        return _trusted_interface().decode_submission_json(raw), ""
    except Exception as exc:  # malformed/deep JSON and concurrent file changes fail closed
        return None, f"submission.json unreadable: {exc!r}"[:300]
    finally:
        if fd is not None:
            os.close(fd)


# --- the scoring entrypoint ---------------------------------------------------

def score_submission(submission_json_path: str, workers: int | None = None,
                     per_boundary_timeout_sec: float = DEFAULT_PER_BOUNDARY_TIMEOUT_SEC,
                     ) -> dict:
    """Score one normalized submission.json; ALWAYS returns a metrics dict.

    valid=1 means the grading pipeline ran end-to-end on a structurally
    conforming submission; per-boundary failures (exception/timeout) zero that
    boundary but keep valid=1. valid=0 (with everything zero) is reserved for
    grader/pipeline failures and structurally invalid submissions.
    """
    t_start = time.monotonic()
    if workers is None:
        workers = default_workers()
    if type(workers) is not int or workers < 1:
        return _zero_metrics("invalid scorer worker count")
    if isinstance(per_boundary_timeout_sec, bool):
        return _zero_metrics("invalid per-boundary timeout")
    try:
        per_boundary_timeout_sec = float(per_boundary_timeout_sec)
    except (TypeError, ValueError, OverflowError):
        return _zero_metrics("invalid per-boundary timeout")
    if (not math.isfinite(per_boundary_timeout_sec)
            or per_boundary_timeout_sec <= 0.0):
        return _zero_metrics("invalid per-boundary timeout")

    # Establish trusted setup before candidate parsing can reject its own input.
    try:
        _trusted_interface()
        _trusted_submission_byte_limit()
    except Exception as exc:
        return _evaluation_failure(f"trusted shape gate unavailable: {exc!r}")

    # 1) Read + reapply the trusted handout shape gate.  The byte/type checks
    # and the cap+1 fd read happen before JSON parsing, so direct scorer callers
    # cannot make grader root parse an unbounded file or follow a symlink.
    submission, read_error = _read_bounded_submission(submission_json_path)
    if read_error:
        return _zero_metrics(read_error)
    submission, err = _trusted_normalize_submission(submission)
    if err:
        return _zero_metrics(err)
    assert submission is not None
    p2_boundary = submission.get("p2_boundary")
    p3_boundaries = submission.get("p3_boundaries")

    # 2) Build the task list.
    tasks = []
    if isinstance(p2_boundary, dict):
        tasks.append({"id": "p2", "kind": "p2", "boundary": p2_boundary})
    for i, boundary in enumerate(p3_boundaries):
        tasks.append({"id": f"p3_{i:02d}", "kind": "p3", "boundary": boundary})

    # 3) Grader venv gate — only when there is anything to evaluate (an empty
    # submission scores a clean zero without touching the venv): missing
    # interpreter -> fail-closed all-zero, valid=0.
    grader_py = grader_python()
    if tasks and not (os.path.isfile(grader_py) or os.path.islink(grader_py)):
        return _evaluation_failure(f"grader venv python missing: {grader_py}")

    metrics = _zero_metrics()
    metrics["valid"] = 1
    metrics["error"] = ""
    metrics["p3_submitted_count"] = len(p3_boundaries)
    metrics["p2_diag"] = {"status": "missing", "error": "p2_boundary is null"}

    driver_out = {"results": {}, "p3_hypervolume": 0.0, "p3_feasible_count": 0,
                  "p3_evaluated_count": 0, "driver_error": ""}
    if tasks:
        # 4) Run the eval driver under the grader venv, in a temp scratch dir.
        # Never let a candidate-influenced TMPDIR select trusted spec or
        # physics-output locations.
        with tempfile.TemporaryDirectory(
            prefix="task_constel_score_", dir="/tmp"
        ) as scratch:
            spec_path = os.path.join(scratch, "spec.json")
            out_path = os.path.join(scratch, "out.json")
            with open(spec_path, "w") as f:
                json.dump({"tasks": tasks, "workers": workers,
                           "per_boundary_timeout_sec": per_boundary_timeout_sec,
                           "scratch_dir": scratch}, f, allow_nan=False)

            # Minimal trusted environment: do not forward candidate or launcher
            # LD_*, Python, uv, XDG, proxy, or temp-directory hooks into the
            # root-owned native physics process.
            env = {
                "PATH": (
                    os.path.dirname(grader_py)
                    + ":/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
                ),
                "HOME": scratch,
                "TMPDIR": scratch,
                "XDG_CACHE_HOME": scratch,
                "LANG": "C.UTF-8",
                "LC_ALL": "C.UTF-8",
                "TZ": "UTC",
                "PYTHONHASHSEED": "0",
            }
            for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
                env[var] = "1"  # one process per boundary; no thread oversubscription
            for var in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
                # Prevent mutable grader-side HF downloads so pinned scoring
                # stays deterministic; this is not the task's network policy.
                env[var] = "1"

            # Outer safety net only — the driver enforces the per-boundary kill.
            # Capped at 6240s so that solve (600s) + restore/capture margin +
            # scoring still fire before harbor's [verifier] timeout_sec=7200
            # kill (a readable zero-metrics error beats a silent verifier
            # abort); the per-boundary 1800s cap is unchanged.
            waves = (len(tasks) + workers - 1) // workers
            outer_timeout = min(per_boundary_timeout_sec * (waves + 1) + 300.0,
                                6240.0)
            driver_cmd = [grader_py]
            # Authoritative loop-test/final always use the fixed grader path. The
            # optional override is a local-test hook whose fake packages may
            # intentionally live on PYTHONPATH.
            if grader_py == GRADER_VENV_PY_DEFAULT:
                driver_cmd.append("-I")
            driver_cmd.extend((_DRIVER_PATH, spec_path, out_path))
            try:
                proc = subprocess.Popen(
                    driver_cmd,
                    stdout=subprocess.DEVNULL,  # vmecpp floods stdout
                    stderr=None,  # inherit: driver progress -> verifier log
                    # Keep the driver and its workers in the inherited oracle
                    # request process group. loop-test cancel/call-timeout can
                    # therefore reap the complete tree instead of leaving an
                    # escaped VMEC worker session behind.
                    env=env, cwd=scratch,
                )
                try:
                    proc.wait(timeout=outer_timeout)
                except subprocess.TimeoutExpired:
                    # SIGTERM invokes the trusted driver's bounded worker
                    # cleanup. SIGKILL is only a last resort if that handler
                    # itself cannot finish; the surrounding loop-test/Harbor
                    # process-group or container deadline remains the final
                    # tree-wide backstop.
                    proc.terminate()
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=30)
                    return _evaluation_failure("eval driver exceeded the outer timeout", "evaluation_timeout")
            except OSError as exc:
                return _evaluation_failure(f"eval driver spawn failed: {exc!r}"[:300])
            if proc.returncode != 0:
                return _evaluation_failure(f"eval driver exited {proc.returncode}")
            try:
                driver_out = _strict_json_load_file(out_path)
            except (OSError, ValueError, TypeError) as exc:
                return _evaluation_failure(f"eval driver output unreadable: {exc!r}"[:300])

    try:
        driver_out, driver_error = _validate_driver_output(driver_out, tasks)
    except Exception as exc:  # defense in depth: the public contract never raises
        return _evaluation_failure(
            f"eval driver output validation failed: {type(exc).__name__}: {exc}"[:300]
        )
    if driver_error:
        return _evaluation_failure(
            f"eval driver output invalid: {driver_error}"[:300]
        )
    assert driver_out is not None

    results = driver_out.get("results") or {}

    # A grader_import_error from ANY worker means the grader venv itself is
    # broken (constellaration failed to import) — a grader failure, never a
    # submission failure: fail closed instead of silently zeroing boundaries.
    for res in results.values():
        if isinstance(res, dict) and res.get("grader_import_error"):
            return _evaluation_failure(
                f"grader venv import failed: {res['grader_import_error']}"[:300])

    # 5) P2: exception/timeout/missing -> score 0, p2_valid 0 (boundary-level
    # failure, NOT a grader failure).
    if isinstance(p2_boundary, dict):
        res = results.get("p2") or {"ok": False, "error": "no result"}
        if res.get("ok"):
            p2_values, p2_error = _finite_p2_values(res)
            if p2_values is None:
                metrics["p2_diag"] = {"status": "error", "error": p2_error}
            else:
                metrics["p2_score"] = _clamp01(p2_values["score"])
                metrics["p2_valid"] = 1
                metrics["p2_diag"] = {
                    "status": "scored",
                    "score": metrics["p2_score"],
                    "objective": p2_values["objective"],
                    "feasibility": p2_values["feasibility"],
                    "error": "",
                }
        else:
            status = "timeout" if res.get("timeout") else "error"
            metrics["p2_diag"] = {"status": status,
                                  "error": str(res.get("error", ""))[:300]}
            if res.get("timeout"):
                metrics["over_budget"] = 1

    # 6) P3: failed boundaries are dropped from the set and counted; the
    # hypervolume/feasible-count come from the driver's official aggregation.
    p3_failed = 0
    for i in range(len(p3_boundaries)):
        tid = f"p3_{i:02d}"
        res = results.get(tid) or {"ok": False, "error": "no result"}
        if res.get("ok"):
            metrics["p3_diag"].append({
                "index": i, "status": "evaluated",
                "feasible": 1 if res.get("feasible") else 0,
                "feasibility": float(res.get("feasibility", math.inf))
                if isinstance(res.get("feasibility"), (int, float)) else -1.0,
                "objectives": res.get("objectives") or [],
                "error": "",
            })
        else:
            p3_failed += 1
            status = "timeout" if res.get("timeout") else "error"
            metrics["p3_diag"].append({"index": i, "status": status,
                                       "feasible": 0,
                                       "error": str(res.get("error", ""))[:300]})
            if res.get("timeout"):
                metrics["over_budget"] = 1
    metrics["p3_failed_count"] = p3_failed
    metrics["p3_evaluated_count"] = driver_out["p3_evaluated_count"]
    metrics["p3_feasible_count"] = driver_out["p3_feasible_count"]
    metrics["p3_hypervolume"] = driver_out["p3_hypervolume"]
    metrics["p3_valid"] = 1 if (len(p3_boundaries) > 0
                                and metrics["p3_evaluated_count"] > 0) else 0

    # 7) Final score.
    metrics["final_score"] = final_score(metrics["p2_score"], metrics["p3_hypervolume"])
    metrics["scoring_wall_sec"] = round(time.monotonic() - t_start, 3)
    return metrics


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: step_3_scorer.py <submission.json> [workers]")
    n_workers = int(sys.argv[2]) if len(sys.argv) > 2 else None
    print(json.dumps(
        score_submission(sys.argv[1], n_workers), indent=2, allow_nan=False
    ))
