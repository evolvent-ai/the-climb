#!/opt/fib-venv/bin/python
"""Final verifier: the candidate against the co-run FlashInfer denominator and the live L0-L3 rungs on one B200."""
from __future__ import annotations

import json
import math
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))
from pipeline import step_1_submission as submission  # noqa: E402
from pipeline import step_2_runner as runner  # noqa: E402
from pipeline import step_3_scorer as scorer  # noqa: E402

FAIL_DETAIL = {
    "reward": 0.0,
    "l1_clear": 0,
    "l2_clear": 0,
    "l3_clear": 0,
    "ladder_progress": 0.0,
    "horizon_index": 0.0,
    "horizon_above_l3": 0,
    "correctness": 0,
    "refs_available": 0,
    "refs_monotonic": 0,
    "regression": 0,
    "dynamics_infer_wall_sec": 0.0,
    "dynamics_steps": 0,
    "dynamics_tokens": 0,
}


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(temporary, 0o644)
    os.replace(temporary, path)


def write_reward(log_dir: Path, detail: dict) -> None:
    finite = {
        key: value
        for key, value in detail.items()
        if isinstance(value, int) or (isinstance(value, float) and math.isfinite(value))
    }
    write_json(log_dir / "reward.json", {"reward": float(finite.get("reward", 0.0))})
    write_json(log_dir / "reward_detail.json", finite)


def fail(log_dir: Path, message: str, started: float) -> None:
    print(f"FAIL: {message}", file=sys.stderr)
    detail = dict(FAIL_DETAIL)
    detail["dynamics_infer_wall_sec"] = time.perf_counter() - started
    write_reward(log_dir, detail)
    raise SystemExit(0)


def warn(message: str) -> None:
    """A recorded diagnostic, not a verdict: the run goes on and pays from the measured position."""
    print(f"WARN: {message}", file=sys.stderr, flush=True)


def progress(score: float, anchors: tuple[float, float, float, float], tie: float) -> float:
    """Rungs cleared, fractional inside the current interval: 0 at the baseline (+tie), 1 at L1, 2 at L2, 3 at L3.

    Each interval adds the clamped fraction of its width the score has covered, formed with the same
    arithmetic the piecewise ladder position always used, so strictly increasing rungs score
    bit-for-bit as before. When a rerun measures rungs equal or out of order (reported through
    refs_monotonic) the sum stays finite in [0, 3] instead of dividing by zero: a zero-width or
    inverted interval counts as cleared once the score reaches its upper rung.
    """
    l0, l1, l2, l3 = anchors
    if score <= l0 + tie:
        return 0.0
    intervals = (
        (score - l0 - tie, l1 - l0 - tie),
        (score - l1, l2 - l1),
        (score - l2, l3 - l2),
    )
    total = 0.0
    for covered, width in intervals:
        if width > 0.0:
            total += max(0.0, min(1.0, covered / width))
        elif covered >= width:
            total += 1.0
    return total


def drain_loop_test(log_dir: Path, started: float) -> None:
    """Stop feedback before either timing leg, using the shared daemon's drain."""
    cli = "/usr/local/bin/loop-test"
    if not os.path.exists(cli):
        return  # Off-image development and unit tests.
    try:
        drained = subprocess.run([sys.executable, "-I", cli, "drain"], timeout=120, check=False)
    except (OSError, subprocess.TimeoutExpired):
        fail(log_dir, "could not drain the loop-test oracle", started)
    if drained.returncode != 0:
        fail(log_dir, "could not drain the loop-test oracle", started)


def main() -> None:
    app_dir = Path(os.environ.get("APP_DIR", "/app"))
    log_dir = Path(os.environ.get("LOG_DIR", "/logs/verifier")).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    drain_loop_test(log_dir, started)
    spec = json.loads((TESTS_DIR / "ladder" / "spec.json").read_text(encoding="utf-8"))
    # Relative to the anchor compared against: the metric spans two orders of
    # magnitude between the L0 anchor and the L4 horizon within one run.
    tie_relative = float(spec["tie_tolerance"])

    def tie_for(anchor: float) -> float:
        return tie_relative * anchor

    try:
        horizon = spec.get("horizon", {})
        l4 = horizon.get("value")
        gates = spec.get("release_gates", {})
        if horizon.get("source") != "none" or horizon.get("measured_live") is not False:
            fail(log_dir, "L4 must declare source none and measured_live false", started)
        if l4 is None:
            if gates.get("l4_fixed_finite_signed", False):
                fail(log_dir, "L4 signing gate is true without a finite value", started)
        elif isinstance(l4, bool) or not isinstance(l4, (int, float)) or not math.isfinite(float(l4)):
            fail(log_dir, "L4 value must be finite", started)
        elif not gates.get("l4_fixed_finite_signed", False):
            fail(log_dir, "finite L4 value lacks signing evidence", started)
        else:
            l4 = float(l4)
        candidate = submission.prepare(app_dir)
        seed = int(os.environ.get("TASK_RUN_SEED", secrets.randbits(63)))
        write_json(log_dir / "run_seed.json", {"run_seed": seed})
        result = runner.run(candidate, seed=seed, include_references=True, traces_dir=log_dir)
        workloads = result["workloads"]
        rows = scorer.latencies(result["candidate_traces"])
        reference_rows = scorer.latencies(result["reference_traces"])
        stale = {uuid: v for uuid, v in result["memo"].items() if v["stale"]}
        if stale:
            worst = next(iter(stale.values()))
            fail(
                log_dir,
                f"candidate answered from a cross-call cache on {len(stale)} replay(s): rewriting the "
                f"inputs moved the matched ratio from {worst['round0']:.4f} to {worst['round1']:.4f}",
                started,
            )
        l0, l1, l2, l3 = (scorer.metric(reference_rows, name, workloads) for name in result["reference_names"])
        score = scorer.metric(rows, candidate.name, workloads)
        if None in (l0, l1, l2, l3):
            fail(log_dir, "a ladder reference failed correctness or execution", started)
        if score is None or not scorer.all_passed(result["stress_traces"], candidate.name):
            fail(log_dir, "candidate failed correctness or execution", started)
        # Reference-side self-consistency (rung ordering, fixed L4 above L3) is a recorded
        # diagnostic, not a gate: the flags go into reward_detail as `refs_monotonic` and
        # `horizon_above_l3`, a WARN line goes to stderr, and neither ever zeroes a run. In rerun
        # mode the candidate is placed against rungs measured in this very run, so a same-run
        # ordering or horizon anomaly is a property of the measurement, not of the candidate
        # (owner decision 2026-09-16, recorded in tests/ladder/spec.json under
        # `verifier_contract_2026_09_16`). The candidate-side detectors above -- correctness,
        # quality, memo, stress, benchmark rows -- are unchanged and still fail closed; a blocked
        # ladder still measures, pays 0.0 below and keeps the would-be reward as `ungated_reward`.
        blocked = bool(spec.get("release_blocked"))
        refs_monotonic = int(l1 > l0 + tie_for(l0) and l2 > l1 + tie_for(l1) and l3 > l2 + tie_for(l2))
        if not refs_monotonic:
            warn(
                f"reference ordering: consecutive rungs are not separated by more than "
                f"{tie_relative:.1%} ({l0} < {l1} < {l2} < {l3}); recorded as refs_monotonic=0, "
                f"the reward is still paid from the measured position"
            )
        horizon_above = int(l4 is not None and l4 > l3 + tie_for(l3))
        if not horizon_above:
            warn(
                "the fixed L4 bound is missing or not above the same-run L3; recorded as "
                "horizon_above_l3=0, horizon_index is 0 for this run"
            )
        grouped = scorer.grouped(rows, candidate.name, workloads)
        ladder_progress = max(0.0, min(3.0, progress(score, (l0, l1, l2, l3), tie_for(l0))))
        l1_clear = int(score + tie_for(l1) >= l1)
        l2_clear = int(score + tie_for(l2) >= l2)
        l3_clear = int(score + tie_for(l3) >= l3)
        l3_strict_clear = score >= l3 + tie_for(l3)
        horizon_linear = max(0.0, min(1.0, (score - l3) / (l4 - l3))) if l3_strict_clear and horizon_above else 0.0
        horizon_index = horizon_linear ** float(spec["horizon"]["gamma"])
        detail = {
            "reward": ladder_progress + horizon_index,
            "l1_clear": l1_clear,
            "l2_clear": l2_clear,
            "l3_clear": l3_clear,
            "ladder_progress": ladder_progress,
            "horizon_index": horizon_index,
            "correctness": grouped["correctness"],
            "refs_available": 1,
            "refs_monotonic": refs_monotonic,
            "regression": int(score + tie_for(l0) < l0),
            "candidate_metric": score,
            "baseline_metric": l0,
            "flashinfer_metric": 1.0,
            "l0_metric": l0,
            "l1_metric": l1,
            "l2_metric": l2,
            "l3_metric": l3,
            "horizon_above_l3": horizon_above,
            "short_speedup": grouped["short_speedup"],
            "medium_speedup": grouped["medium_speedup"],
            "long_speedup": grouped["long_speedup"],
            "baseline_leg_ratio": scorer.baseline_leg_ratio(rows, reference_rows, workloads),
            "candidate_matched_ratio_min": scorer.min_matched_ratio(result["candidate_traces"], candidate.name),
            "stress_matched_ratio": scorer.min_matched_ratio(result["stress_traces"], candidate.name),
            "run_seed": seed,
            "dynamics_infer_wall_sec": time.perf_counter() - started,
            "dynamics_steps": 1,
            "dynamics_tokens": 0,
        }
        if l4 is not None:
            detail["horizon_value"] = l4
        ratios = scorer.matched_ratios(result["candidate_traces"], candidate.name)
        for trace in workloads:
            detail[f"candidate_matched_ratio_seq_len_{int(trace.workload.axes['seq_len'])}"] = ratios.get(trace.workload.uuid, 0.0)
        for tier, name in zip(("l0", "l1", "l2", "l3"), result["reference_names"]):
            detail[f"{tier}_matched_ratio_min"] = scorer.min_matched_ratio(result["reference_traces"], name)
        # An unsigned ladder pays no reward; the metrics stay in the detail for calibration.
        if blocked:
            detail["release_blocked"] = 1
            detail["ungated_reward"] = detail["reward"]
            detail["reward"] = 0.0
        write_reward(log_dir, detail)
        print(json.dumps(detail, sort_keys=True))
    except SystemExit:
        raise
    except Exception as exc:
        fail(log_dir, f"verifier exception: {type(exc).__name__}: {exc}", started)


if __name__ == "__main__":
    main()
