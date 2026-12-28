"""Reward parsing and coarse-score helpers."""
from __future__ import annotations

import json
import math
from pathlib import Path

FAIL_REWARD = {
    "reward": 0.0,
    "l1_clear": 0,
    "l2_clear": 0,
    "l3_clear": 0,
    "ladder_progress": 0.0,
    "horizon_index": 0.0,
    "correctness": 0,
}


def fail_reward(_reason: str = "") -> dict[str, float]:
    return dict(FAIL_REWARD)


def _finite(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def detail_from_stdout(stdout: str, *, strict: bool = False) -> dict:
    for line in reversed(stdout.splitlines()):
        if line.startswith("LADDER_JSON="):
            try:
                payload = json.loads(line[len("LADDER_JSON="):])
            except json.JSONDecodeError:
                if strict:
                    raise ValueError("invalid evaluator result") from None
                return fail_reward("bad ladder json")
            if strict:
                if not isinstance(payload, dict) or _finite(payload.get("correctness")) is None:
                    raise ValueError("missing evaluator validity result")
                if float(payload["correctness"]) > 0 and _finite(payload.get("agent_metric")) is None:
                    raise ValueError("missing finite evaluation metric")
            return payload if isinstance(payload, dict) else fail_reward("bad ladder payload")
    if strict:
        raise ValueError("missing evaluator result")
    return fail_reward("missing ladder json")


def normalize_detail(detail: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in detail.items():
        number = _finite(value)
        if number is not None:
            out[str(key)] = number
    if "reward" not in out:
        out["reward"] = 0.0
    out["reward"] = max(0.0, min(4.0, out["reward"]))
    return out


def write_reward_files(log_dir: str | Path, detail: dict[str, float]) -> None:
    log = Path(log_dir)
    log.mkdir(parents=True, exist_ok=True)
    reward = {"reward": float(detail.get("reward", 0.0))}
    (log / "reward.json").write_text(json.dumps(reward, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (log / "reward_detail.json").write_text(json.dumps(detail, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def coarse_scores(detail: dict[str, float]) -> dict[str, float]:
    """Proposal Q5 return spec: the hidden-set score, and nothing about the ladder.

    Q5 says "return only `distogram_ce`, the micro-mean over the full hidden set,
    in nats, lower is better, rounded to 4 decimal places", and its explicit
    do-not-return list includes **reference scores**.

    This previously returned `hidden_quick = reward / 4`, i.e. normalised ladder
    progress. That breaks both halves of the spec: it is not the metric, and
    because reward is built from the L1/L2/L3 anchors a solver can invert it to
    locate the reference rungs -- exactly the disclosure Q5 forbids. Q5 does list
    "return only a ladder band" as a FALLBACK, but only if a leave-one-out query
    simulation can recover members or slices; it is not the primary shape, and no
    such analysis had been done to justify jumping to it.

    A single global micro-mean over 63.4M pairs at 4 dp, under the 5-call cap, is
    the designed feedback: it cannot isolate a crop, and it says nothing about
    where the rungs are.

    Invalid attempts "produce no scientific score" (Q5), so the metric is omitted
    rather than faked; `status` carries the rejection signal.
    """
    correctness = float(detail.get("correctness", 0.0))
    if correctness <= 0.0:
        return {"status": 0.0}
    metric = detail.get("agent_metric")
    if metric is None or not math.isfinite(float(metric)):
        return {"status": 0.0}
    return {"distogram_ce": round(float(metric), 4), "status": 1.0}
