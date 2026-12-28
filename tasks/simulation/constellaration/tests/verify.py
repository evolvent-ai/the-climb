#!/usr/bin/env python3
"""VERIFIER entrypoint for ConStellaration P2/P3 (eval_only, precomputed ladder).

The authoritative grader restores the fixed ``/app/interface.py`` and executes
it (``--run``, the one step that runs candidate code: it imports the editable
``solve.py`` per ``config.yaml`` and rewrites the canonical artifact), then
captures exactly ``/app/submission.json`` through anchored, no-follow file
descriptors into private root-owned scratch. The grader-owned handout
independently normalizes that JSON before the pinned
``/opt/constellaration-venv`` recomputes all physics and scores;
candidate-reported numbers are ignored.

ladder_mode = precomputed: only the AGENT's captured submission is scored live;
the L1/L2/L3 reference scores are read from signed tests/ladder/l*/meta.yaml.

PARTIAL-LADDER SEMANTICS (higher-is-better metric, final = 0.5*p2 +
0.5*min(hv/200, 1)): rungs may be signed as a PREFIX L1..Lk (k=0..3).
  * no rung signed -> refs_available=0, reward 0;
  * L1..Lk signed  -> refs_available=1, ladder_progress = seg(baseline->L1)
    [+ seg(L1->L2)] [+ seg(L2->L3)], capped at k; unsigned rungs contribute
    nothing (their clear flags stay 0 and the horizon term stays 0);
  * all three signed -> the horizon term activates (same code path — segment
    count and cap follow the signed-rung count).
  * tie_tolerance is an ABSOLUTE final_score margin, enforced over every
    active adjacent anchor pair: baseline < L1 [< L2] [< L3 < L4], each gap
    strictly greater than the tolerance (L4 is required once L3 is signed).
    A violation, a missing/non-finite active anchor, or a non-prefix
    signature pattern such as L3 signed while L2 is not fails closed:
    reward 0 with reference_failed=1. Clear flags are diagnostics at
    target - tolerance; they do not define the continuous reward segments.

Sequence:
  1. Restore the declared fixed public ``interface.py`` from the root-owned
     handout. The scorer itself loads that handout copy directly.
  2. Execute the restored interface (step_2_solver: ``interface.py --run
     --output`` under the pinned grader venv inside the shared candidate_exec
     sandbox — no network route, read-only /app, one writable /output seam,
     wall budget from ladder spec.json#budgets.solve_timeout_sec, sandbox torn
     down on expiry). On success the staged artifact is root-validated and
     atomically installed back at /app/submission.json.
  3. Capture the canonical JSON artifact into a private 0700 scratch dir
     (step_2_runner: anchored directory/file fds, O_NOFOLLOW, regular-file and
     fixed-byte-cap checks, bounded read, pre/post mutation detection).
  4. Score the captured bytes grader-side (step_3_scorer):
     reapply the root-owned handout normalizer, then evaluate the P2 single
     boundary, P3 set hypervolume, parallel workers, per-boundary 1800s hard
     kill, per-boundary exceptions zeroed/dropped (a raising boundary is a
     property of the submission, not a grader failure).
  5. Compute the partial ladder from signed meta.yaml plus the baseline
     in spec.json (see above); horizon from spec.json#horizon once L3 is signed.
  6. Fail closed: write reward.json (single canonical scalar; harbor's Mean
     metric needs exactly one key) + the full breakdown to reward_detail.json
     (adds final_score / p2_score / p3_hypervolume / p3_feasible_count — all
     finite, never null), then exit 0 on EVERY failure path.

Env: APP_DIR, TESTS_DIR, LOG_DIR, TASK_SCORE_WORKERS,
TASK_PER_BOUNDARY_TIMEOUT_SEC (main() deliberately scrubs it — plus
TASK_GRADER_VENV_PY and TASK_INTERNAL_ALLOW_LOOP_TEST_DEBUG_SUBSET — so the final
verify always runs the pinned defaults; the overrides exist for dev
harnesses and unit tests, which call the internals directly).

tests/test.sh is the narrow trusted wrapper (system PATH, scrubbed Python
env, `/usr/local/bin/python3 -I /opt/task_grader/verify.py`); loop-test drain,
APP_DIR fallback, and debug-env scrubbing live in main() below.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TESTS_DIR)

# Pin the sandbox loader before the pipeline imports read it (test.sh already
# scrubs the Python env; this makes the final-verify path self-defending too).
os.environ.pop("TASK_INFRA_DIR", None)

from pipeline import step_1_submission as submission  # noqa: E402
from pipeline import step_2_runner as runner  # noqa: E402
from pipeline import step_2_solver as solver_step  # noqa: E402
from pipeline import step_3_scorer as scorer  # noqa: E402

# Flat all-zero reward emitted on every fail-closed path. horizon_value /
# *_metric are OMITTED (never null).
_FAIL_REWARD = {
    "reward": 0.0,
    "l1_clear": 0, "l2_clear": 0, "l3_clear": 0,
    "ladder_progress": 0.0,
    "horizon_index": 0.0,
    "correctness": 0,
    "refs_available": 0, "refs_monotonic": 0, "reference_failed": 0,
    "over_budget": 0,
    "regression": 0,
    "final_score": 0.0,
    "p2_score": 0.0, "p2_valid": 0,
    "p3_hypervolume": 0.0, "p3_feasible_count": 0, "p3_valid": 0,
    "p3_submitted_count": 0, "p3_evaluated_count": 0, "p3_failed_count": 0,
    "scoring_wall_sec": 0.0,
    "artifact_capture_wall_sec": 0.0,
}


# --- reward.json plumbing -------------------------------------------------

from pathlib import Path
sys.path.insert(0, "/opt/task_infra")
try:
    from metadata import load_metadata, validate_metadata
except ModuleNotFoundError:
    from climb_bench.metadata import load_metadata, validate_metadata


def _flat_finite(d: dict) -> dict:
    """Keep only finite int/float values; drop None/dict/list/NaN/Inf. Harbor
    parses reward.json wholesale into dict[str, float|int]."""
    out = {}
    for k, v in d.items():
        if isinstance(v, bool):
            out[k] = int(v)
        elif isinstance(v, int):
            out[k] = v
        elif isinstance(v, float) and math.isfinite(v):
            out[k] = v
    return out


def _atomic_json(path: str, obj: dict) -> None:
    directory = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(prefix=".task_reward_", dir=directory)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        # 0o644, not 0o600: these are post-agent VERIFIER outputs harbor must read
        # back. On local docker the verifier dir is a bind mount and this file is
        # root-owned on the host, so an owner-only mode locks harbor's own process
        # out (PermissionError on reward.json). Nothing agent-visible lives here.
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def _write_reward(log_dir: str, reward: dict) -> None:
    """reward.json carries ONLY the single canonical scalar — harbor's default
    Mean metric requires exactly one key per trial. The full diagnostic
    breakdown (ladder rungs, horizon, P2/P3 metrics, timings, ...) goes to
    the sibling reward_detail.json, which never reaches harbor's metric step."""
    os.makedirs(log_dir, exist_ok=True)
    detail = _flat_finite(reward)
    _atomic_json(os.path.join(log_dir, "reward.json"), {"reward": detail.get("reward", 0.0)})
    _atomic_json(os.path.join(log_dir, "reward_detail.json"), detail)


def _write_evidence_manifest(log_dir: str, manifest: dict) -> None:
    try:
        _atomic_json(os.path.join(log_dir, "submission_capture.json"), manifest)
    except OSError as exc:
        print(f"[final evidence] manifest write failed: {exc}", file=sys.stderr)


def _start_final_evidence(app_dir: str, log_dir: str) -> tuple[str | None, dict]:
    """Keep each final attempt distinct, including a failed solve after a success."""
    manifest = {
        "schema_version": 1,
        "phase": "final",
        "directory": None,
        "source_observation": "before_solve",
        "source_closure": {
            "status": "requires_harbor_artifact_collection",
            "source": "/app",
            "manifest": "../artifacts/manifest.json",
        },
        "solver_status": "not_started",
        "scoring_status": "not_started",
        "files": {"submission.json": {"status": "not_captured"}},
    }
    evidence_dir = None
    try:
        os.makedirs(log_dir, exist_ok=True)
        evidence_dir = tempfile.mkdtemp(prefix="final_submission_", dir=log_dir)
        # Final-only, like reward.json: readable by Harbor on a host bind mount.
        os.chmod(evidence_dir, 0o755)
        manifest["directory"] = os.path.basename(evidence_dir)
        manifest["files"].update(runner.preserve_entrypoints(app_dir, evidence_dir))
    except OSError as exc:
        manifest["collection_error"] = str(exc)
    _write_evidence_manifest(log_dir, manifest)
    return evidence_dir, manifest


def _fail(log_dir: str, msg: str) -> None:
    """Write the all-zero reward and exit 0 (fail-closed)."""
    print(f"FAIL: {msg}", file=sys.stderr)
    _write_reward(log_dir, dict(_FAIL_REWARD))
    sys.exit(0)


# --- ladder helpers (higher-is-better, partial prefix) ----------------------

def _seg_higher(metric, lo_anchor, hi_anchor):
    """Higher-is-better segment progress: 0 at lo_anchor (worse rung), 1 at
    hi_anchor (better rung)."""
    if not (math.isfinite(metric) and math.isfinite(lo_anchor) and math.isfinite(hi_anchor)):
        return 0.0
    if hi_anchor <= lo_anchor:
        return 1.0 if metric >= hi_anchor else 0.0
    frac = (metric - lo_anchor) / (hi_anchor - lo_anchor)
    return max(0.0, min(1.0, frac))


def _load_rung_scores(tests_dir: str) -> dict:
    """Read signed scores from tests/ladder/l{1,2,3}/meta.yaml.

    "Signed" = score.value non-null AND signature_sha256 + source_sha256 both
    non-empty. This task accepts a signed PREFIX:
    returns {"L1","L2","L3": float|None, "signed_count": 0..3,
    "prefix_ok": bool, "source"}. signed_count is the length of the maximal
    signed prefix; prefix_ok is False when a rung is signed ABOVE an unsigned
    one (e.g. L3 signed, L2 not) — that pattern fails closed upstream."""
    out = {"L1": None, "L2": None, "L3": None,
           "source": "unavailable", "signed_count": 0, "prefix_ok": True}
    for tag, rung in (("L1", "l1"), ("L2", "l2"), ("L3", "l3")):
        p = os.path.join(tests_dir, "ladder", rung, "meta.yaml")
        if not os.path.isfile(p):
            continue
        try:
            meta = load_metadata(Path(p))
            validate_metadata(meta, rung=rung, mode="precomputed")
        except Exception:  # noqa: BLE001
            meta = None
        if not isinstance(meta, dict):
            continue
        sc = meta["score"]
        val = sc.get("value") if isinstance(sc, dict) else None
        sig = sc.get("signature_sha256") if isinstance(sc, dict) else None
        src_hash = sc.get("source_sha256") if isinstance(sc, dict) else None
        has_signed_metadata = bool(isinstance(sig, str) and sig.strip()
                                   and isinstance(src_hash, str) and src_hash.strip())
        if val is not None and has_signed_metadata:
            try:
                fv = float(val)
                if math.isfinite(fv):
                    out[tag] = fv
            except (TypeError, ValueError):
                pass
    signed = [out[t] is not None for t in ("L1", "L2", "L3")]
    # Maximal signed prefix; any signed rung beyond an unsigned one breaks the
    # prefix shape (fail-closed upstream: reward 0 + reference_failed).
    count = 0
    for flag in signed:
        if not flag:
            break
        count += 1
    out["signed_count"] = count
    out["prefix_ok"] = all(not signed[i] for i in range(count, 3))
    if count:
        out["source"] = "ladder_meta_signed"
    return out


# --- Main -----------------------------------------------------------------

def _drain_loop_test(log_dir: str) -> bool:
    """Stop feedback and wait out any in-flight oracle before trusted grading.

    Returns False (after writing the all-zero reward) when a present loop-test
    CLI refuses to drain. A missing CLI means a dev/unit-test context — skip.
    """
    cli = "/usr/local/bin/loop-test"
    if not os.path.exists(cli):
        return True
    import subprocess  # noqa: PLC0415 — only needed on the in-image path
    try:
        proc = subprocess.run([cli, "drain"], timeout=120, check=False)
        ok = proc.returncode == 0
    except Exception:  # noqa: BLE001 — drain failure is fail-closed
        ok = False
    if not ok:
        _fail(log_dir, "could not drain the loop-test oracle")
    return ok


def main() -> None:
    tests_dir = os.environ.get("TESTS_DIR", _TESTS_DIR)
    log_dir = os.environ.get("LOG_DIR", "/logs/verifier")
    # Final verification must run the pinned defaults: scrub the dev/debug
    # knobs (unit tests call the internals directly, so this only affects
    # the trusted entrypoint).
    for knob in ("TASK_GRADER_VENV_PY", "TASK_PER_BOUNDARY_TIMEOUT_SEC",
                 "TASK_INTERNAL_ALLOW_LOOP_TEST_DEBUG_SUBSET"):
        os.environ.pop(knob, None)
    if not _drain_loop_test(log_dir):
        return
    try:
        app_dir = submission.restore_fixed_files(
            submission.resolve_app_dir(), tests_dir
        )
    except Exception as exc:  # noqa: BLE001 — fixed-file failure is fail-closed
        _fail(log_dir, f"fixed-file restoration failed: {type(exc).__name__}")

    try:
        with open(os.path.join(tests_dir, "ladder", "spec.json")) as f:
            cfg = json.load(f)
    except Exception:  # noqa: BLE001 — ladder config missing: defaults below
        cfg = {}
    baseline_cfg = cfg.get("baseline", {})
    if not isinstance(baseline_cfg, dict):
        baseline_cfg = {}
    horizon_cfg = cfg.get("horizon", {})
    if not isinstance(horizon_cfg, dict):
        horizon_cfg = {}

    def _finite_float(value):
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return None
        return parsed if math.isfinite(parsed) else None

    baseline_metric = _finite_float(baseline_cfg.get("value"))
    horizon_value = _finite_float(horizon_cfg.get("value"))
    tie_tolerance = _finite_float(cfg.get("tie_tolerance", 0.005))
    gamma = _finite_float(horizon_cfg.get("gamma", 1.0))
    # The tolerance is a non-negative absolute distance. Invalid config is a
    # reference failure handled below, after live scoring diagnostics have
    # still been collected.
    tolerance_ok = tie_tolerance is not None and tie_tolerance >= 0.0
    if not tolerance_ok:
        tie_tolerance = 0.0
    gamma_ok = gamma is not None and gamma > 0.0
    if not gamma_ok:
        gamma = 1.0

    budgets_cfg = cfg.get("budgets", {})
    if not isinstance(budgets_cfg, dict):
        budgets_cfg = {}
    solve_budget = _finite_float(budgets_cfg.get("solve_timeout_sec"))
    if solve_budget is None or solve_budget <= 0.0:
        solve_budget = 600.0

    # Harbor's /app archive is best-effort and may already have failed. These
    # small final outputs travel independently with the normal verifier logs.
    evidence_dir, evidence = _start_final_evidence(app_dir, log_dir)
    evidence["solver_status"] = "started"
    _write_evidence_manifest(log_dir, evidence)

    # Execute the restored fixed interface: it imports the editable solve.py
    # per config.yaml and rewrites the canonical /app/submission.json, which
    # the capture below then reads.
    solved = solver_step.run_interface(app_dir, timeout_sec=solve_budget)
    evidence["solver_status"] = "failed" if solved.get("error") else "succeeded"
    _write_evidence_manifest(log_dir, evidence)
    print(f"[step_2a] solve wall={solved['elapsed_s']:.2f}s "
          f"error={solved.get('error') or ''}", file=sys.stderr)
    if solved.get("error"):
        _fail(log_dir, f"interface run failed: {solved['error']}")

    # Capture candidate bytes once into grader-private scratch. The scorer only
    # sees this immutable-by-candidate copy, never the live /app path.
    # Do not honor candidate-controlled TMPDIR for grader-private captures.
    scratch_dir = tempfile.mkdtemp(prefix="task_constel_verify_", dir="/tmp")
    try:
        os.chmod(scratch_dir, 0o700)
    except OSError:
        pass
    try:
        run = runner.capture_submission(app_dir, scratch_dir, evidence_dir=evidence_dir)
        evidence["files"]["submission.json"] = run.get("evidence", {
            "status": "not_captured", "error": run.get("error") or "evidence unavailable",
        })
        _write_evidence_manifest(log_dir, evidence)
        capture_wall = float(run.get("elapsed_s") or 0.0)
        print(f"[step_2] artifact capture wall={capture_wall:.2f}s "
              f"error={run.get('error') or ''}", file=sys.stderr)
        if run.get("error") or not run.get("submission_path"):
            _fail(log_dir, f"artifact capture failed: {run.get('error') or 'no submission.json'}")

        # --- Step 5: score grader-side (pinned venv, parallel, per-boundary
        # kill). Never raises; valid=0 all-zero is the fail-closed shape. ---
        evidence["scoring_status"] = "started"
        _write_evidence_manifest(log_dir, evidence)
        scoring = scorer.score_submission(
            run["submission_path"],
            workers=None,  # TASK_SCORE_WORKERS else min(16, ncpu)
            per_boundary_timeout_sec=_per_boundary_timeout(),
        )
        evidence["scoring_status"] = "returned"
        evidence["scoring_valid"] = scoring.get("valid")
        _write_evidence_manifest(log_dir, evidence)
        print(f"[step_3] p2={scoring['p2_score']:.6f} (valid={scoring['p2_valid']}) "
              f"hv={scoring['p3_hypervolume']:.4f} "
              f"feasible={scoring['p3_feasible_count']}/{scoring['p3_submitted_count']} "
              f"final={scoring['final_score']:.9f} valid={scoring['valid']} "
              f"wall={scoring['scoring_wall_sec']:.1f}s "
              f"error={scoring.get('error', '')}", file=sys.stderr)
        print(f"[step_3] p2_diag={scoring.get('p2_diag')}", file=sys.stderr)
        for diag in scoring.get("p3_diag") or []:
            print(f"[step_3] p3_diag={diag}", file=sys.stderr)

        agent_metric = float(scoring["final_score"])
        correctness = 1 if scoring.get("valid") == 1 else 0

        # --- Step 6: partial-ladder from signed meta.yaml (higher-is-better).
        ref = _load_rung_scores(tests_dir)
        l1_metric, l2_metric, l3_metric = ref["L1"], ref["L2"], ref["L3"]
        signed_count = int(ref["signed_count"])
        prefix_ok = bool(ref["prefix_ok"])
        print(f"[setup] reference source: {ref['source']} "
              f"(L1={l1_metric} L2={l2_metric} L3={l3_metric} "
              f"signed_count={signed_count} prefix_ok={prefix_ok})", file=sys.stderr)

        def _strictly_better_higher(worse, better):
            return (worse is not None and better is not None
                    and math.isfinite(worse) and math.isfinite(better)
                    and better > worse + tie_tolerance)

        # Every active adjacent pair needs an absolute-tolerance-strict gap.
        # L4 only becomes active once the full L1/L2/L3 prefix is signed.
        refs_monotonic = 1
        if not tolerance_ok or baseline_metric is None:
            refs_monotonic = 0
        if signed_count >= 1 and not _strictly_better_higher(
                baseline_metric, l1_metric):
            refs_monotonic = 0
        if signed_count >= 2 and not _strictly_better_higher(l1_metric, l2_metric):
            refs_monotonic = 0
        if signed_count >= 3:
            if not _strictly_better_higher(l2_metric, l3_metric):
                refs_monotonic = 0
            if (not gamma_ok
                    or not _strictly_better_higher(l3_metric, horizon_value)):
                refs_monotonic = 0

        # The baseline and absolute tolerance are authoritative reference
        # configuration even in a partial ladder, so malformed values fail
        # closed rather than silently reverting to the historical zero cliff.
        reference_failed = 1 if (not prefix_ok or not refs_monotonic) else 0
        if reference_failed:
            print(f"  [refs] SIGNED references invalid "
                  f"(prefix_ok={prefix_ok}, monotonic={refs_monotonic}, "
                  f"baseline={baseline_metric}, L1={l1_metric}, "
                  f"L2={l2_metric}, L3={l3_metric}, L4={horizon_value}, "
                  f"tolerance={tie_tolerance}, gamma={gamma}); "
                  f"failing closed (reward 0)",
                  file=sys.stderr)
        refs_available = 1 if (signed_count > 0 and prefix_ok and refs_monotonic) else 0
        if not refs_available and not reference_failed:
            print(f"  [refs] no signed reference rung yet "
                  f"(source={ref['source']}); emitting clean refs_available=0 zero",
                  file=sys.stderr)

        def clears(target_metric):
            return 1 if (refs_available and correctness == 1
                         and target_metric is not None and math.isfinite(target_metric)
                         and agent_metric >= target_metric - tie_tolerance) else 0

        # Unsigned rungs never clear: with L3 unsigned, l3_clear==0 by
        # construction (target None) and the horizon term below stays 0.
        l1_clear = clears(l1_metric)
        l2_clear = clears(l2_metric) if signed_count >= 2 else 0
        l3_clear = clears(l3_metric) if signed_count >= 3 else 0

        if refs_available and correctness == 1:
            # Continuous progress begins at the measured starter baseline.
            # Clear flags above remain discrete diagnostics only.
            progress = _seg_higher(agent_metric, baseline_metric, l1_metric)
            if signed_count >= 2:
                progress += _seg_higher(agent_metric, l1_metric, l2_metric)
            if signed_count >= 3:
                progress += _seg_higher(agent_metric, l2_metric, l3_metric)
            ladder_progress = max(0.0, min(float(signed_count), progress))
        else:
            ladder_progress = 0.0

        # Horizon: proxy upper envelope from spec.json#horizon. It is withheld
        # for a partial ladder; in a full ladder its finite value, positive
        # gamma, and L3->L4 gap were already validated above.
        if (signed_count >= 3 and l3_clear == 1 and horizon_value is not None
                and math.isfinite(horizon_value) and l3_metric is not None
                and _strictly_better_higher(l3_metric, horizon_value)):
            frac = (agent_metric - l3_metric) / (horizon_value - l3_metric)
            horizon_index = max(0.0, min(1.0, frac)) ** gamma
        else:
            horizon_index = 0.0

        reward = ladder_progress + horizon_index

        regression = 0  # no dynamically evaluated starter anchor in precomputed mode

        def _r(x, digits=6):
            if x is None:
                return None
            try:
                xf = float(x)
            except (TypeError, ValueError):
                return None
            return round(xf, digits) if math.isfinite(xf) else None

        # Final reporting only; scientific reward and horizon are already fixed.
        if os.environ.get("CLIMB_STRICT_CLEAR_FINAL"):
            try:
                sys.path.insert(0, "/run/climb-strict-clear")
                from clear_native import emit_raw_inputs
                emit_raw_inputs(__file__, agent_metric, {"l1": l1_metric, "l2": l2_metric, "l3": l3_metric},
                                valid=bool(correctness), eligible={level: bool(refs_available) and signed_count >= index for index, level in enumerate(("l1", "l2", "l3"), 1)})
            except Exception as exc:
                print(f"[strict-clear reporting unavailable] {exc}", file=sys.stderr)

        out = {
            "reward": round(reward, 4),
            "l1_clear": l1_clear, "l2_clear": l2_clear, "l3_clear": l3_clear,
            "ladder_progress": round(ladder_progress, 4),
            "horizon_index": round(horizon_index, 4),
            "horizon_value": _r(horizon_value),
            "correctness": correctness,
            "refs_available": refs_available,
            "refs_monotonic": refs_monotonic,
            "reference_failed": reference_failed,
            "refs_signed_count": signed_count,
            "over_budget": int(scoring.get("over_budget") or 0),
            # 9-digit receipts: the ladder signing caliber is %.9f (the L3
            # threshold has 9 decimals), so the release-critical scores must
            # resolve at least that precision in verifier-side receipts.
            "agent_metric": _r(agent_metric, 9),
            "baseline_metric": _r(baseline_metric),
            "l1_metric": _r(l1_metric),
            "l2_metric": _r(l2_metric),
            "l3_metric": _r(l3_metric),
            "regression": regression,
            # scoring breakdown (all finite)
            "final_score": _r(agent_metric, 9),
            "p2_score": _r(scoring["p2_score"]),
            "p2_valid": int(scoring["p2_valid"]),
            "p3_hypervolume": _r(scoring["p3_hypervolume"], 4),
            "p3_feasible_count": int(scoring["p3_feasible_count"]),
            "p3_valid": int(scoring["p3_valid"]),
            "p3_submitted_count": int(scoring["p3_submitted_count"]),
            "p3_evaluated_count": int(scoring["p3_evaluated_count"]),
            "p3_failed_count": int(scoring["p3_failed_count"]),
            "scoring_wall_sec": _r(scoring["scoring_wall_sec"], 2),
            "artifact_capture_wall_sec": _r(capture_wall, 2),
        }
        _write_reward(log_dir, out)
        print(f"reward written: {_flat_finite(out)}", file=sys.stderr)
    finally:
        shutil.rmtree(scratch_dir, ignore_errors=True)


def _per_boundary_timeout() -> float:
    raw = os.environ.get("TASK_PER_BOUNDARY_TIMEOUT_SEC", "")
    try:
        val = float(raw)
        if val > 0:
            return val
    except ValueError:
        pass
    return scorer.DEFAULT_PER_BOUNDARY_TIMEOUT_SEC


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 — fail-closed on any unexpected error
        log_dir = os.environ.get("LOG_DIR", "/logs/verifier")
        print(f"FATAL: verify crashed: {exc!r}", file=sys.stderr)
        _write_reward(log_dir, dict(_FAIL_REWARD))
        sys.exit(0)
