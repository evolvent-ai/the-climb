#!/usr/bin/env python3
"""VERIFIER entrypoint (eval_only, precomputed ladder).

Authoritative grader. It restores the fixed worker tree, re-runs the agent's
policy modules against a pristine staged copy of that tree on the hidden panel,
recomputes E itself, and never trusts a number the submission printed.

ladder_mode = precomputed: only the AGENT's policy is propagated live; L1/L2/L3
read their signed scores from tests/ladder/l*/meta.yaml. The rungs are full
128-identity panels each, and the metric is stochastic, so re-running them per
verify would both triple the cost and put seed noise into the targets — see
solution/reference.md for the justification of the deviation from the
eval_only default.

The agent is scored on the mean of spec.json#score_labels = 50 independent
final hidden panels against signed rung means (with signed q95 targets reported
as self-equivalence diagnostics). Six panels were not enough: the
shipped L2-L3 gap is smaller than one single-panel sd, which left a 40.6%
chance that an L2-equivalent policy cleared L3 — observed, not projected. See
solution/reference.md section 15 and tests/ladder/calibrate.py.

Sequence:
  1. restore [files].fixed into /app from the handout;
  2. validate the live policy venv path without executing agent-writable code;
  3. run interface.py --check in the candidate sandbox (else try the newest
     loop-test source snapshot with the same live venv);
  4. load the hidden panel + its full-density numerical reference arrays (grader-side only);
  5. draw spec.json#score_labels FRESH random seed labels up front, propagate
     the hidden panel once per label (at most max_parallel_panels at a time,
     each under the same per-panel wall) and average in label order;
  6. score with step_3_scorer (work-integrity checks included);
  7. ladder + horizon;
  8. fail closed: always write reward.json and exit 0.

Env: APP_DIR, TESTS_DIR, LOG_DIR, TIME_LIMIT_SEC.
"""
from __future__ import annotations

import concurrent.futures
import importlib.util
import json
import math
import os
import subprocess
import sys
import time

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TESTS_DIR)


from pathlib import Path
sys.path.insert(0, "/opt/task_infra")
try:
    from metadata import load_metadata, validate_metadata
except ModuleNotFoundError:
    from climb_bench.metadata import load_metadata, validate_metadata


def _sanitize_env() -> None:
    """Pin every path this grader resolves through an environment variable.

    test.sh already scrubs the Python environment; this makes the final-verify
    path self-defending. TASK_INFRA_DIR matters most: the broker importlib-loads
    ``$TASK_INFRA_DIR/candidate_exec.py`` and runs it as root, so it must be the
    baked /opt/task_infra and nothing else. The handout knobs are dropped so the
    fixed bytes always come from the root-owned tests/_handout — the same set
    loop_test_cli.py drops, so both entrypoints resolve identically.

    TASK_WORKER_PYTHON is deliberately KEPT: it is set by the image (never by the
    agent) and names the system interpreter that carries numpy/scipy.
    """
    for var in ("TASK_INFRA_DIR", "FIXED_FILES_JSON", "HANDOUT_DIR",
                "TASK_INTERNAL_FIXED_FILES_JSON", "TASK_INTERNAL_HANDOUT_DIR"):
        os.environ.pop(var, None)


_sanitize_env()

from pipeline import step_1_submission as submission  # noqa: E402
from pipeline import step_2_runner as runner  # noqa: E402
from pipeline import step_3_scorer as scorer  # noqa: E402
from ladder import contract as ladder_contract  # noqa: E402
import holdout  # noqa: E402

def _verify_label() -> str:
    """A FRESH high-entropy seed label for every scored run.

    This used to be the constant "PF", and that constant was the whole task's
    weak point. The panel's randomness is a deterministic function of
    (label, case_id) through oqmd/rng.py, which is a FIXED, agent-visible module
    -- so with the label known, a policy can reconstruct every identity's uniform
    table, predict the realised control-variate increment before it happens, and
    steer MARTINGALE_CV.beta to inject a chosen offset into the predictions. The
    increment is mean-zero in EXPECTATION, but a score is one realisation, and a
    realisation on a constant seed is predictable. Demonstrated end to end: an
    otherwise-honest policy went from clearing 0/3 rungs to 3/3.

    A fresh 128-bit label makes the table unreconstructible, so beta multiplies
    something the policy genuinely cannot foresee and the mean-zero argument
    holds for the realisation too. Nothing else moves: the rungs were measured
    over the FORM000..FORM399 family and their signatures seal that family, not
    this label. Labels are exchangeable draws, so the agent's single-panel run is
    as comparable to the signed means as it ever was.

    The drawn label is reported in reward_detail.json so a scored run stays
    reproducible after the fact.
    """
    import secrets
    return "PF" + secrets.token_hex(16)


def _verify_labels(count: int) -> list:
    """Draw the whole bundle's labels UP FRONT, unique, before any work starts.

    Drawing all of them first is what makes the sample size a property of the
    protocol rather than of the schedule: no label can be chosen after an
    earlier panel's outcome is known, and the aggregation order is fixed before
    the first panel runs. 128 bits makes a collision impossible in practice, so
    a duplicate means the entropy source is broken and the bundle must not be
    scored on a sample that is smaller than it claims.
    """
    labels = [_verify_label() for _ in range(int(count))]
    if len(set(labels)) != len(labels):
        raise ValueError("drew duplicate scoring labels; refusing to score")
    return labels

_FAIL_REWARD = {
    "reward": 0.0,
    "l1_clear": 0, "l2_clear": 0, "l3_clear": 0,
    "ladder_progress": 0.0,
    "horizon_index": 0.0,
    "dynamics_train_wall_sec": 0.0, "dynamics_steps": 0,
    "dynamics_tokens": 0, "dynamics_infer_wall_sec": 0.0,
    "correctness": 0,
    "refs_available": 0, "refs_monotonic": 0, "over_budget": 0,
    "regression": 0,
    "valid": 0,
}


def _flat_finite(d: dict) -> dict:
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
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def _write_reward(log_dir: str, reward: dict) -> None:
    os.makedirs(log_dir, exist_ok=True)
    detail = _flat_finite(reward)
    _atomic_json(os.path.join(log_dir, "reward.json"),
                 {"reward": detail.get("reward", 0.0)})
    _atomic_json(os.path.join(log_dir, "reward_detail.json"), detail)


def _fail(log_dir: str, msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    _write_reward(log_dir, dict(_FAIL_REWARD))
    sys.exit(0)


def _load_snapshot_helper():
    path = os.path.join(os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"),
                        "snapshot_restore.py")
    try:
        spec = importlib.util.spec_from_file_location("task_snapshot_restore", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception:  # noqa: BLE001
        return None


def _venv_python_error(venv_dir: str) -> str:
    py = runner.policy_python(venv_dir)
    if not (os.path.isfile(py) or os.path.islink(py)):
        return f"agent venv python missing: {venv_dir}/bin/python"
    return ""


def _make_source_readable(source_root: str) -> None:
    """Make an extracted snapshot traversable and read-only for the policy uid."""
    for root, dirs, files in os.walk(source_root):
        os.chmod(root, 0o555)
        for name in dirs:
            os.chmod(os.path.join(root, name), 0o555)
        for name in files:
            os.chmod(os.path.join(root, name), 0o444)


def _select_source_root(live_app_dir: str, tests_dir: str,
                        venv_dir: str) -> tuple[str, str]:
    """Use live source when runnable, otherwise the newest runnable snapshot."""
    live_app_dir = os.path.abspath(live_app_dir)
    tests_dir = os.path.abspath(tests_dir)
    venv_dir = os.path.abspath(venv_dir)
    gate_err = runner.run_interface_check(live_app_dir, venv_dir).get("error", "")
    if not gate_err:
        return live_app_dir, ""

    snapshots = _load_snapshot_helper()
    if snapshots is None:
        return live_app_dir, gate_err

    def _snapshot_runs(snapshot_root: str) -> bool:
        snapshot_root = os.path.abspath(snapshot_root)
        try:
            submission.restore_fixed_files(snapshot_root, tests_dir)
            _make_source_readable(snapshot_root)
            return not runner.run_interface_check(
                snapshot_root, venv_dir).get("error", "")
        except Exception:  # noqa: BLE001
            return False

    try:
        alternate = snapshots.restore_latest(_snapshot_runs)
    except Exception:  # noqa: BLE001
        alternate = None
    if alternate:
        return os.path.abspath(alternate), ""
    return live_app_dir, gate_err


def _seg_lower(metric, hi_anchor, lo_anchor):
    if not all(isinstance(x, float) and math.isfinite(x)
               for x in (metric, hi_anchor, lo_anchor)):
        return 0.0
    if hi_anchor <= lo_anchor:
        return 1.0 if metric <= lo_anchor else 0.0
    return max(0.0, min(1.0, (hi_anchor - metric) / (hi_anchor - lo_anchor)))


def _ladder_outcome(agent_metric, means, *, refs_available, correctness,
                    horizon_value, gamma, starter_metric=None):
    """Score binary clears, continuous 3-segment ladder progress, and horizon.

    All reward coordinates use the signed rung means (matching strict-clear):
    continuous interpolation across starter -> L1 -> L2 -> L3, plus post-L3
    horizon progress toward ``horizon_value``.
    """
    zero = {
        "l1_clear": 0,
        "l2_clear": 0,
        "l3_clear": 0,
        "ladder_progress": 0.0,
        "horizon_index": 0.0,
    }
    if not refs_available or not correctness or not math.isfinite(agent_metric):
        return zero
    try:
        l1_mean, l2_mean, l3_mean = (
            float(means["L1"]), float(means["L2"]), float(means["L3"])
        )
        starter = float(starter_metric)
    except (KeyError, TypeError, ValueError):
        return zero
    if not all(math.isfinite(value)
               for value in (starter, l1_mean, l2_mean, l3_mean)):
        return zero
    if not (starter > l1_mean):
        return zero

    l1_clear = int(agent_metric <= l1_mean)
    l2_clear = int(agent_metric <= l2_mean)
    l3_clear = int(agent_metric <= l3_mean)
    ladder_progress = max(
        0.0,
        min(
            3.0,
            _seg_lower(agent_metric, starter, l1_mean)
            + _seg_lower(agent_metric, l1_mean, l2_mean)
            + _seg_lower(agent_metric, l2_mean, l3_mean),
        ),
    )
    horizon_index = 0.0
    if (l3_clear and horizon_value is not None
            and math.isfinite(horizon_value) and l3_mean > horizon_value):
        frac = (l3_mean - agent_metric) / (l3_mean - horizon_value)
        horizon_index = max(0.0, min(1.0, frac)) ** float(gamma)
    return {
        "l1_clear": l1_clear,
        "l2_clear": l2_clear,
        "l3_clear": l3_clear,
        "ladder_progress": ladder_progress,
        "horizon_index": horizon_index,
    }


def _clear_config(cfg):
    """Load the one supported operational-clear contract without defaults.

    NO DEFAULTS anywhere in here. A scoring parameter that goes missing must
    stop the run, not fall back to a value nobody signed. The protocol
    identifier is read from the spec and checked against the single string in
    ladder/contract.py, which every rung meta and every rung signature also
    carries -- before 2026-08-13 the spec said "normal-q90-v1" while the
    signatures said "six-case-panel-v2-q90-clear" and nothing compared them.
    """
    if "clear_quantile" not in cfg:
        raise ValueError("ladder/spec.json has no clear_quantile")
    clear_quantile = float(cfg["clear_quantile"])
    if clear_quantile != ladder_contract.CLEAR_QUANTILE:
        raise ValueError("only the signed q95 clear contract is supported")
    if "clear_protocol" not in cfg:
        raise ValueError("ladder/spec.json has no clear_protocol")
    clear_protocol = str(cfg["clear_protocol"])
    ladder_contract.validate_protocol(clear_protocol)
    clear_tolerance = float(cfg.get("clear_tolerance", 0.0))
    if clear_tolerance != 0.0:
        raise ValueError("clear_tolerance must remain zero under q95 targets")
    return clear_quantile, clear_protocol


def _scoring_plan(cfg):
    """Sample count, concurrency cap and the end-to-end deadline, all required.

    ``score_labels`` is the STATISTICAL sample count; ``max_parallel_panels`` is
    an operator scheduling cap with no effect on the number; ``score_elapsed_sec``
    is the wall deadline for the whole bundle and is deliberately NOT the sum of
    the per-panel walls -- summed shard time and elapsed time are different
    quantities once panels run concurrently.
    """
    plan = {}
    for key in ("score_labels", "max_parallel_panels", "score_elapsed_sec",
                "panel_workers"):
        if key not in cfg:
            raise ValueError(f"ladder/spec.json has no {key}")
        plan[key] = cfg[key]
    score_labels = int(plan["score_labels"])
    max_parallel = int(plan["max_parallel_panels"])
    panel_workers = int(plan["panel_workers"])
    elapsed_budget = float(plan["score_elapsed_sec"])
    if score_labels <= 0:
        raise ValueError("score_labels must be positive")
    if not 1 <= max_parallel <= score_labels:
        raise ValueError("max_parallel_panels must be in [1, score_labels]")
    if panel_workers <= 0:
        raise ValueError("panel_workers must be positive")
    if not (math.isfinite(elapsed_budget) and elapsed_budget > 0.0):
        raise ValueError("score_elapsed_sec must be a positive number")
    return score_labels, max_parallel, panel_workers, elapsed_budget


def _load_rung_scores(tests_dir: str, *, score_labels: int,
                      clear_quantile: float, clear_protocol: str) -> dict:
    out = {
        "means": {"L1": None, "L2": None, "L3": None},
        "targets": {"L1": None, "L2": None, "L3": None},
        "source": "unavailable",
        "from_reference": False,
    }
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
        sc = {**meta["score"], **meta["attributes"]}
        val = sc.get("value") if isinstance(sc, dict) else None
        target = sc.get("clear_target") if isinstance(sc, dict) else None
        sig = sc.get("signature_sha256") if isinstance(sc, dict) else None
        src = sc.get("source_sha256") if isinstance(sc, dict) else None
        signed = bool(isinstance(sig, str) and sig.strip()
                      and isinstance(src, str) and src.strip())
        if val is not None and target is not None and signed:
            try:
                ladder_contract.validate_score(
                    sc,
                    score_labels=score_labels,
                    clear_quantile=clear_quantile,
                    clear_protocol=clear_protocol,
                )
                fv = float(val)
                ft = float(target)
                if math.isfinite(fv) and math.isfinite(ft):
                    out["means"][tag] = fv
                    out["targets"][tag] = ft
            except (TypeError, ValueError) as exc:
                # Say WHY out loud. A rung silently dropped here becomes a
                # clean zero for an honest submission, and the usual cause is
                # exactly the drift this check exists to catch: a meta signed
                # under one clear protocol read by a verifier running another.
                print(f"  [refs] {tag} rejected: {exc}", file=sys.stderr)
    if all(out[family][tag] is not None
           for family in ("means", "targets")
           for tag in ("L1", "L2", "L3")):
        out["source"] = "ladder_meta_signed"
        out["from_reference"] = True
    return out


def _drain_loop_test(log_dir: str) -> None:
    """Stop mid-run feedback and wait out any in-flight oracle before grading.

    Absolute path, not a bare name: PATH no longer carries /app/.venv/bin (see
    test.sh), and resolving the drain command through an agent-writable bin dir
    is exactly what that wrapper exists to prevent.
    """
    import subprocess
    try:
        proc = subprocess.run(["/usr/local/bin/loop-test", "drain"],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              timeout=300)
    except Exception as exc:  # noqa: BLE001
        _fail(log_dir, f"could not drain the loop-test oracle: {exc!r}")
        return
    if proc.returncode != 0:
        tail = (proc.stderr or b"").decode("utf-8", "replace")[-300:]
        _fail(log_dir, f"loop-test drain exited {proc.returncode}: {tail}")


def _resolve_app_dir() -> str:
    """/app in shared mode; the collected artifact tree under a separate-mode
    harness, which uploads it to /logs/artifacts/app."""
    app_dir = os.environ.get("APP_DIR", "/app")
    if (not os.path.isdir(os.path.join(app_dir, "candidate"))
            and os.path.isdir("/logs/artifacts/app/candidate")):
        return "/logs/artifacts/app"
    return app_dir


def main() -> None:
    tests_dir = os.environ.get("TESTS_DIR", _TESTS_DIR)
    log_dir = os.environ.get("LOG_DIR", "/logs/verifier")
    os.makedirs(log_dir, exist_ok=True)
    _drain_loop_test(log_dir)
    try:
        live_app_dir = submission.restore_fixed_files(_resolve_app_dir(), tests_dir)
    except Exception as exc:  # noqa: BLE001
        _fail(log_dir, f"fixed-file restore failed: {exc!r}")

    venv_dir = runner.policy_venv(live_app_dir)
    venv_err = _venv_python_error(venv_dir)
    if venv_err:
        _fail(log_dir, venv_err)

    app_dir, gate_err = _select_source_root(live_app_dir, tests_dir, venv_dir)
    if app_dir != os.path.abspath(live_app_dir):
        print("[snapshot] /app unrunnable; verifying the latest loop-test "
              "snapshot instead", file=sys.stderr)
    if gate_err:
        _fail(log_dir, gate_err)

    with open(os.path.join(tests_dir, "ladder", "spec.json")) as f:
        cfg = json.load(f)
    wall = float(os.environ.get("TIME_LIMIT_SEC", cfg.get("panel_wall_sec", 900)))
    # NO DEFAULT. The old fallback was 0.00035, which is LARGER than the
    # 3.3203e-4 the L2-L3 gap can absorb -- so a spec.json missing this key would
    # silently set refs_monotonic = 0 and score every submission 0.0, announced
    # only on stderr. A missing scoring parameter must fail loudly instead.
    if "tie_tolerance" not in cfg:
        _fail(log_dir, "ladder/spec.json has no tie_tolerance; refusing to score")
    tie_tolerance = float(cfg["tie_tolerance"])
    try:
        clear_quantile, clear_protocol = _clear_config(cfg)
        k, max_parallel, panel_workers, elapsed_budget = _scoring_plan(cfg)
    except (TypeError, ValueError) as exc:
        _fail(log_dir, str(exc))
    horizon_cfg = cfg.get("horizon", {}) or {}
    gamma = float(horizon_cfg.get("gamma", 1.0))
    raw_starter = (cfg.get("reference_targets") or {}).get("baseline")
    if raw_starter is None:
        _fail(log_dir, "ladder/spec.json has no reference_targets.baseline; refusing to score")
    try:
        starter_metric = float(raw_starter)
    except (TypeError, ValueError) as exc:
        _fail(log_dir, f"invalid reference_targets.baseline: {exc}")
    if not math.isfinite(starter_metric):
        _fail(log_dir, "reference_targets.baseline must be finite; refusing to score")

    try:
        cases = holdout.final_cases()
        references = holdout.final_reference(tests_dir)
    except Exception as exc:  # noqa: BLE001
        _fail(log_dir, f"final panel unavailable: {exc!r}")

    handout = submission.default_handout_dir(tests_dir)

    # SCORE THE AGENT THE SAME WAY THE RUNGS ARE SCORED: on a MEAN, not on one
    # draw. L1/L2/L3 carry 400-label means; comparing a single agent panel
    # against them put a mean and a sample in the same inequality, and the
    # single-run spread (2.9e-4) is larger than the L2-L3 separation, so a
    # single panel simply cannot resolve the top of the ladder. k panels on k
    # fresh labels cut that spread by sqrt(k); spec.json's tie_tolerance is
    # derived from the SAME k and says so.
    #
    # k is 50 and not 6 because six labels could not satisfy both halves of an
    # error contract at once: with the shipped L2-L3 gap smaller than one
    # single-panel sd, six labels left a 40.6% chance that an L2-equivalent
    # policy clears L3 -- measured, not projected, when a maintainer rerun of
    # solution/L2 cleared L3 by 1.6e-6 and scored the maximum 3.0.
    #
    # The panels run CONCURRENTLY, capped at max_parallel_panels. That is a
    # scheduling decision and nothing else: the sample size, the per-panel wall,
    # the per-panel worker count and the aggregation order are all fixed before
    # the first panel starts, so completion order cannot move the number. Each
    # run_panel call gets its own private scratch and its own exchange root
    # (step_2_runner.mkdtemp / run_panel.mkdtemp), so no writable state, output
    # path or RNG stream is shared between panels and no panel can observe an
    # earlier one's result.
    #
    # Every panel gets the same per-panel wall, so the agent-facing budget is
    # untouched -- this costs the GRADER k times as much, not the submission.
    # Any single invalid panel invalidates the submission: budget and legality
    # must hold every time, not on average, and a partial mean is never scored.
    try:
        labels = _verify_labels(k)
    except ValueError as exc:
        _fail(log_dir, str(exc))
    # Auditability: the reward dict is numeric-only (_flat_finite drops
    # strings), so drawn labels go on the verifier log, which is collected. A
    # maintainer can replay any scored panel; without this a random label would
    # make a scored run unreproducible.
    for i, label_i in enumerate(labels):
        print(f"[seed] panel {i + 1}/{k} label = {label_i}", file=sys.stderr)
    print(f"[plan] {k} panels, <={max_parallel} at a time, "
          f"{panel_workers} worker(s) per panel, {wall:.0f}s per panel, "
          f"{elapsed_budget:.0f}s for the bundle", file=sys.stderr)

    # Indexed by label position, never by completion order.
    panel_scores = [None] * k
    panel_groups = [None] * k
    panel_walls, wall_used, category = [], 0.0, ""
    valid = 1

    def _score_one(index):
        result = runner.run_panel(handout, app_dir, cases, label=labels[index],
                                  wall_sec=wall, workers=panel_workers,
                                  venv_dir=venv_dir)
        return index, result

    started = time.monotonic()
    deadline = started + elapsed_budget
    pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=max_parallel, thread_name_prefix="task-panel")
    pending = {pool.submit(_score_one, i) for i in range(k)}
    done_count = 0
    try:
        while pending and valid:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                valid, category = 0, "timeout"
                print(f"[budget] bundle exceeded the {elapsed_budget:.0f}s "
                      f"scoring deadline after {done_count} panel(s)",
                      file=sys.stderr)
                break
            done, pending = concurrent.futures.wait(
                pending, timeout=remaining,
                return_when=concurrent.futures.FIRST_COMPLETED)
            if not done:
                valid, category = 0, "timeout"
                print(f"[budget] bundle exceeded the {elapsed_budget:.0f}s "
                      f"scoring deadline after {done_count} panel(s)",
                      file=sys.stderr)
                break
            for future in done:
                try:
                    index, result = future.result()
                except Exception as exc:  # noqa: BLE001
                    valid, category = 0, "runtime"
                    print(f"[invalid] a panel raised: {exc!r}", file=sys.stderr)
                    break
                done_count += 1
                wall_used += float(result.get("wall_sec", 0.0))
                try:
                    scored_i = scorer.score_panel(result, references, cases)
                except scorer.Invalid as exc:
                    valid, category = 0, exc.category
                    print(f"[invalid] panel {index + 1}: {exc.category}: "
                          f"{exc.detail}", file=sys.stderr)
                    break
                panel_scores[index] = float(scored_i["E"])
                panel_groups[index] = scored_i.get("groups") or {}
                panel_walls.append(float(result.get("wall_sec", 0.0)))
                print(f"[panel] {index + 1}/{k} E={panel_scores[index]:.6f} "
                      f"done={done_count}/{k} "
                      f"elapsed={time.monotonic() - started:.1f}s",
                      file=sys.stderr)
    finally:
        for future in pending:
            future.cancel()
        # Never join: an in-flight panel is already bounded by run_panel's own
        # hard-kill grace, and blocking here would spend the verifier's
        # remaining container time on work whose result can no longer be used.
        pool.shutdown(wait=False, cancel_futures=True)
    elapsed = time.monotonic() - started

    # FAIL CLOSED on a short bundle. The signed targets are calibrated for a
    # mean of exactly k panels; averaging fewer would silently widen the
    # estimator and hand back a number the contract does not cover.
    panels = [value for value in panel_scores if value is not None]
    if valid and len(panels) == k:
        agent_metric = sum(panels) / k
        group_names = sorted(set.intersection(*(set(pg) for pg in panel_groups)))
        groups_mean = {
            g: sum(float(pg[g]) for pg in panel_groups) / k
            for g in group_names
        }
        scored = {"E": agent_metric, "groups": groups_mean, "cases": {}}
    else:
        if valid:
            print(f"[invalid] only {len(panels)}/{k} panels completed; a "
                  f"partial mean is not a score", file=sys.stderr)
        valid = 0
        agent_metric = scorer.INVALID_SCORE
        scored = {"E": agent_metric, "groups": {}, "cases": {}}
        category = category or "runtime"

    print(f"[score] E={agent_metric:.6f} = mean of {len(panels)}/{k} panels "
          f"valid={valid} elapsed={elapsed:.1f}s summed_panel_wall="
          f"{wall_used:.1f}s per_panel_limit={wall:.0f}s", file=sys.stderr)

    ref = _load_rung_scores(
        tests_dir, score_labels=k, clear_quantile=clear_quantile,
        clear_protocol=clear_protocol
    )
    l1_metric, l2_metric, l3_metric = (
        ref["means"]["L1"], ref["means"]["L2"], ref["means"]["L3"]
    )
    l1_target, l2_target, l3_target = (
        ref["targets"]["L1"], ref["targets"]["L2"], ref["targets"]["L3"]
    )
    refs_from_reference = bool(ref.get("from_reference"))

    def _strictly_better_lower(worse, better):
        # tie_tolerance is ABSOLUTE (tests/ladder/spec.json): E is bounded in
        # [0,1] and sits near 0.02, so a relative band would not correspond to
        # the release check, which compares |L2 - L3| directly.
        return (worse is not None and better is not None
                and math.isfinite(worse) and math.isfinite(better)
                and worse > better + tie_tolerance)

    if refs_from_reference:
        refs_monotonic = int(
            starter_metric > l1_metric
            and _strictly_better_lower(l1_metric, l2_metric)
            and _strictly_better_lower(l2_metric, l3_metric)
            and _strictly_better_lower(l1_target, l2_target)
            and _strictly_better_lower(l2_target, l3_target)
        )
        if not refs_monotonic:
            print(f"  [refs] NON-MONOTONIC signed references (starter="
                  f"{starter_metric}, means={l1_metric}/{l2_metric}/{l3_metric}, "
                  f"targets={l1_target}/{l2_target}/{l3_target}, tol={tie_tolerance}); "
                  f"failing closed", file=sys.stderr)
    else:
        refs_monotonic = 0
        print(f"  [refs] reward-bearing references unavailable "
              f"(source={ref['source']}); emitting a clean zero", file=sys.stderr)
    refs_available = 1 if (refs_from_reference and refs_monotonic) else 0

    # PER-PANEL, not cumulative. infer_wall_sec governs one six-case panel; with
    # score_labels > 1 the sum trivially exceeds it, and comparing the sum against
    # it failed an honest submission for being scored more times. The cumulative
    # budget is score_wall_sec and is enforced inside the scoring loop above.
    worst_panel_wall = max(panel_walls) if panel_walls else wall_used
    over_budget = 1 if worst_panel_wall > wall else 0
    correctness = 1 if (valid and math.isfinite(agent_metric)
                        and not over_budget) else 0

    raw_hv = horizon_cfg.get("value", None)
    try:
        horizon_value = float(raw_hv) if raw_hv is not None else None
    except (TypeError, ValueError):
        horizon_value = None
    outcome = _ladder_outcome(
        agent_metric,
        ref["means"],
        refs_available=bool(refs_available),
        correctness=bool(correctness),
        horizon_value=horizon_value,
        gamma=gamma,
        starter_metric=starter_metric,
    )
    l1_clear = outcome["l1_clear"]
    l2_clear = outcome["l2_clear"]
    l3_clear = outcome["l3_clear"]
    ladder_progress = outcome["ladder_progress"]
    horizon_index = outcome["horizon_index"]
    q95_ready = bool(refs_available and correctness)
    l1_q95_equiv = int(q95_ready and agent_metric <= l1_target)
    l2_q95_equiv = int(q95_ready and agent_metric <= l2_target)
    l3_q95_equiv = int(q95_ready and agent_metric <= l3_target)

    def _r(x):
        if x is None:
            return None
        try:
            xf = float(x)
        except (TypeError, ValueError):
            return None
        return round(xf, 6) if math.isfinite(xf) else None

    # Final reporting only; scientific reward and horizon are already fixed.
    if os.environ.get("CLIMB_STRICT_CLEAR_FINAL"):
        try:
            sys.path.insert(0, "/run/climb-strict-clear")
            from clear_native import emit_raw_inputs
            emit_raw_inputs(__file__, agent_metric, {level.lower(): ref["means"][level] for level in ("L1", "L2", "L3")},
                            valid=bool(correctness) and bool(valid) and not bool(over_budget), eligible={level: bool(refs_available) for level in ("l1", "l2", "l3")})
        except Exception as exc:
            print(f"[strict-clear reporting unavailable] {exc}", file=sys.stderr)

    out = {
        "reward": round(ladder_progress + horizon_index, 4),
        "l1_clear": l1_clear, "l2_clear": l2_clear, "l3_clear": l3_clear,
        "ladder_progress": round(ladder_progress, 4),
        "horizon_index": round(horizon_index, 4),
        "horizon_value": _r(horizon_value),
        "dynamics_train_wall_sec": 0.0,
        "dynamics_steps": 0,
        "dynamics_tokens": 0,
        # the number the per-panel budget governs; total_wall_sec is the
        # grader-side cost of scoring k panels and is not a budget.
        "dynamics_infer_wall_sec": round(worst_panel_wall, 3),
        "total_wall_sec": round(wall_used, 3),
        # elapsed_sec is what score_elapsed_sec actually governs. With panels
        # running concurrently it is the smaller of the two and the summed
        # panel wall is only a cost figure.
        "elapsed_sec": round(elapsed, 3),
        "n_panels": len(panels),
        "score_labels": k,
        "max_parallel_panels": max_parallel,
        "correctness": correctness,
        "valid": valid,
        "failure_code": scorer.failure_code(category) if category else 0,
        "refs_available": refs_available,
        "refs_monotonic": refs_monotonic,
        # Fail-closed marker: 1 whenever the signed references could not be
        # used (an unsigned rung, protocol drift or a non-monotonic ladder).
        "reference_failed": int(not refs_available),
        "over_budget": over_budget,
        "agent_metric": _r(agent_metric),
        "l1_metric": _r(l1_metric), "l2_metric": _r(l2_metric),
        "l3_metric": _r(l3_metric),
        "l1_clear_target": _r(l1_target),
        "l2_clear_target": _r(l2_target),
        "l3_clear_target": _r(l3_target),
        "l1_q95_equiv": l1_q95_equiv,
        "l2_q95_equiv": l2_q95_equiv,
        "l3_q95_equiv": l3_q95_equiv,
        "regression": 0,
    }
    for group, value in (scored.get("groups") or {}).items():
        out[f"group_{group}"] = _r(value)
    _write_reward(log_dir, out)
    print(f"reward written: {_flat_finite(out)}", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        log_dir = os.environ.get("LOG_DIR", "/logs/verifier")
        print(f"FATAL: verify crashed: {exc!r}", file=sys.stderr)
        _write_reward(log_dir, dict(_FAIL_REWARD))
        sys.exit(0)
