"""Summarize final verifier decisions from Harbor jobs or a results export."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .clear_policy import LEVELS, POLICY_SHA256, POLICY_VERSION, evaluate_strict_clear
from .clear_results import ClearResultsError, policy_binding, read_clear_results

_SCORES = tuple(f"{level}_clear" for level in LEVELS) + ("horizon_index",)


def _rounded(value: float | None) -> float | None:
    return round(value, 4) if value is not None else None


@dataclass
class LadderSummary:
    n_tasks: int
    l1_clear_rate: float | None
    l2_clear_rate: float | None
    l3_clear_rate: float | None
    hard_ladder_score: float   # mean of canonical reward scalars
    horizon_index: float | None
    correctness_rate: float | None
    tasks: tuple[str, ...]
    available_tasks: dict[str, tuple[str, ...]]
    clear_counts: dict[str, int]
    cohort_id: str | None = None

    @property
    def available_counts(self) -> dict[str, int]:
        return {key: len(tasks) for key, tasks in self.available_tasks.items()}

    def as_dict(self) -> dict:
        result = {
            "n_tasks": self.n_tasks,
            "l1_clear_rate": _rounded(self.l1_clear_rate),
            "l2_clear_rate": _rounded(self.l2_clear_rate),
            "l3_clear_rate": _rounded(self.l3_clear_rate),
            "hard_ladder_score": round(self.hard_ladder_score, 4),
            "horizon_index": _rounded(self.horizon_index),
            "correctness_rate": _rounded(self.correctness_rate),
        }
        counts = self.available_counts
        return {
            **result,
            "cohort_id": self.cohort_id,
            "clear_policy": policy_binding(),
            "available_counts": counts,
            "unavailable_counts": {key: self.n_tasks - n for key, n in counts.items()},
            "clear_rate_denominator": "available",
            "coverage": {
                level: {
                    "total": self.n_tasks,
                    "available": counts[f"{level}_clear"],
                    "unknown": self.n_tasks - counts[f"{level}_clear"],
                    "clear_count": self.clear_counts[level],
                } for level in LEVELS
            },
        }

    def __str__(self) -> str:
        lines = [f"  Trials           {self.n_tasks}"]
        for level, counts in self.as_dict()["coverage"].items():
            lines.append(f"  {level.upper()} cleared       {counts['clear_count']}/{counts['available']}"
                         f"    ({counts['unknown']} unavailable)")
        horizon = _rounded(self.horizon_index)
        lines.append(f"  Horizon Index    {horizon if horizon is not None else 'unavailable'}")
        lines.append(f"  Mean reward      {self.hard_ladder_score:.4f}")
        return "\n".join(lines)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _known_mean(rewards: list[dict], key: str) -> float | None:
    values = [float(row[key]) for row in rewards if row[key] is not None]
    return _mean(values) if values else None


def summarize(rewards: list[dict]) -> LadderSummary:
    """Average the trials from load_rewards, tracking availability per metric."""
    if not rewards:
        raise ClearResultsError("No final verifier results found")
    return LadderSummary(
        n_tasks=len(rewards),
        l1_clear_rate=_known_mean(rewards, "l1_clear"),
        l2_clear_rate=_known_mean(rewards, "l2_clear"),
        l3_clear_rate=_known_mean(rewards, "l3_clear"),
        hard_ladder_score=_mean([float(row["reward"]) for row in rewards]),
        horizon_index=_known_mean(rewards, "horizon_index"),
        correctness_rate=_known_mean(rewards, "correctness"),
        cohort_id=rewards[0].get("cohort_id"),
        available_tasks={key: tuple(sorted(row["task"] for row in rewards
                                           if row[key] is not None))
                         for key in (*_SCORES, "correctness")},
        tasks=tuple(sorted(row["task"] for row in rewards)),
        clear_counts={level: sum(row[f"{level}_clear"] == 1 for row in rewards)
                      for level in LEVELS},
    )


def search_lift(off: LadderSummary, on: LadderSummary) -> dict[str, float | None]:
    """Search-On minus Search-Off, per headline metric."""
    if off.cohort_id != on.cohort_id or off.tasks != on.tasks:
        raise ClearResultsError("Search lift requires the same task cohort")
    if off.available_tasks != on.available_tasks:
        raise ClearResultsError("Search lift requires matching available decisions")

    def difference(left: float | None, right: float | None) -> float | None:
        return round(right - left, 4) if left is not None and right is not None else None

    return {
        "hard_ladder_score_lift": difference(off.hard_ladder_score, on.hard_ladder_score),
        "l2_clear_rate_lift": difference(off.l2_clear_rate, on.l2_clear_rate),
        "l3_clear_rate_lift": difference(off.l3_clear_rate, on.l3_clear_rate),
        "horizon_index_lift": difference(off.horizon_index, on.horizon_index),
    }


def _trial(path: Path) -> dict:
    """Read the canonical scalar and the decision inputs from the same verifier."""
    scalar = json.loads(path.read_bytes())
    detail = json.loads(path.with_name("reward_detail.json").read_bytes())
    if not isinstance(detail, dict) or not isinstance(scalar, dict):
        raise ValueError("Expected JSON objects")
    reward = scalar.get("reward")
    if (type(reward) not in (int, float) or not 0 <= reward <= 4
            or detail.get("reward") != reward):
        raise ValueError("Missing or inconsistent verifier reward")
    if (detail.get("clear_policy") != POLICY_VERSION
            or detail.get("clear_policy_sha256") != POLICY_SHA256):
        raise ValueError("Result does not match the installed scoring policy")

    snapshot = detail.get("clear_snapshot")
    row = {"reward": reward, "correctness": detail.get("correctness")}
    if row["correctness"] not in (None, 0, 1):
        raise ValueError("Invalid correctness flag")
    if snapshot is None:
        # Task failures can occur before a metric exists. Missing references
        # and infrastructure failures cannot establish a level decision.
        failed = detail.get("reference_failed") or detail.get("infra_error") or detail.get("host_timeout")
        if (reward or any(detail.get(key) for key in _SCORES)
                or not (failed or row["correctness"] == 0 or detail.get("evaluation_completed") is False)):
            raise ValueError("Missing decision inputs")
        row["task"] = path.parent.parent.name.split("__", 1)[0]
        row.update(dict.fromkeys(_SCORES, None if failed else 0))
        return row

    refs = snapshot["references"]
    decision = evaluate_strict_clear(
        snapshot["task"], snapshot["candidate"],
        {key: refs[key]["reference"] for key in LEVELS},
        valid=snapshot["valid"], eligible={key: refs[key]["eligible"] for key in LEVELS},
    )
    if any(detail.get(key) != value for key, value in decision.items()):
        raise ValueError("Clear flags or thresholds differ from the original measurements")
    row["task"] = Path(snapshot["task"]).name
    for level in LEVELS:
        key = f"{level}_clear"
        status = refs[level]["status"]
        row[key] = decision[key] if status in {"clear", "within_margin", "invalid_candidate"} else None
    horizon = detail["horizon_index"]
    if (type(horizon) not in (int, float) or not 0 <= horizon <= 1
            or (horizon and not row["l3_clear"])):
        raise ValueError("Invalid Horizon Index")
    row["horizon_index"] = horizon if row["l3_clear"] is not None else None
    return row


def load_rewards(jobs_dir: str | Path, *, cohort_id: str | None = None) -> list[dict]:
    """Read original job outputs once, excluding copies in collected artifacts."""
    path = Path(jobs_dir)
    if path.is_file():
        export = read_clear_results(path, clear_version=POLICY_VERSION, cohort_id=cohort_id)
        if export["clear_policy"] != policy_binding():
            raise ClearResultsError("Export uses a different scoring policy")
        return export["records"]
    if cohort_id is not None:
        raise ClearResultsError("Only exported results carry a cohort ID")
    if not path.is_dir():
        raise ClearResultsError(f"No such job directory: {path}")
    rows = []
    for result in sorted(path.rglob("verifier/reward.json")):
        if any(part in {"artifacts", "scientific_output"} for part in result.relative_to(path).parts):
            continue
        try:
            rows.append(_trial(result))
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise ClearResultsError(f"{result}: {error}") from error
    return rows
