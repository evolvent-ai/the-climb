"""Aggregate explicitly selected legacy rewards or versioned clear exports.

Strict clear rates use known decisions and report their denominators. Rewards
remain the original canonical numeric scalars under either selection.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .clear_results import ClearResultsError, read_clear_results, validate_clear_records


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
    clear_version: str = "legacy"
    cohort_id: str | None = None
    policy_binding: dict | None = None
    available_tasks: dict[str, tuple[str, ...]] | None = None
    tasks: tuple[str, ...] = ()
    clear_counts: dict[str, int] | None = None

    @property
    def available_counts(self) -> dict[str, int]:
        return {key: len(tasks) for key, tasks in (self.available_tasks or {}).items()}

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
        if self.clear_version != "legacy":
            result.update(clear_version=self.clear_version, cohort_id=self.cohort_id,
                          clear_policy=self.policy_binding,
                          available_counts=self.available_counts,
                          unavailable_counts={key: self.n_tasks - count
                                              for key, count in self.available_counts.items()},
                          clear_rate_denominator="available",
                          coverage={level: {"total": self.n_tasks,
                              "available": self.available_counts[level + "_clear"],
                              "unknown": self.n_tasks - self.available_counts[level + "_clear"],
                              "clear_count": (self.clear_counts or {}).get(level, 0)}
                              for level in ("l1", "l2", "l3")})
        return result

    def __str__(self) -> str:
        d = self.as_dict()
        summary = (
            f"  tasks            : {d['n_tasks']}\n"
            f"  L1 clear rate    : {d['l1_clear_rate']}\n"
            f"  L2 clear rate    : {d['l2_clear_rate']}\n"
            f"  L3 clear rate    : {d['l3_clear_rate']}\n"
            f"  Hard LADDER Score: {d['hard_ladder_score']}   (headline)\n"
            f"  Horizon Index    : {d['horizon_index']}\n"
            f"  correctness rate : {d['correctness_rate']}"
        )
        if self.clear_version != "legacy":
            coverage = ", ".join(f"{key}={count}/{self.n_tasks}"
                                 for key, count in self.available_counts.items())
            summary += (f"\n  clear policy     : {self.clear_version}"
                        f"\n  cohort           : {self.cohort_id}"
                        f"\n  known decisions  : {coverage}")
        return summary


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _known_mean(rewards: list[dict], key: str) -> float | None:
    values = [float(row[key]) for row in rewards if row[key] is not None]
    return _mean(values) if values else None


def summarize(rewards: list[dict], *, clear_version: str = "legacy",
              cohort_id: str | None = None) -> LadderSummary:
    """Average one explicitly selected scoring version and cohort.

    ``legacy`` preserves flat/sibling-file aggregation and its historical missing
    diagnostic defaults. An exact policy version accepts validated derived rows
    only; unavailable decisions have separate denominators and never count as
    failures. The scalar reward uses every selected task in both modes.
    """
    if clear_version != "legacy":
        binding = validate_clear_records(rewards, clear_version=clear_version,
                                         cohort_id=cohort_id)
        keys = ("l1_clear", "l2_clear", "l3_clear", "horizon_index", "correctness")
        return LadderSummary(
            n_tasks=len(rewards),
            l1_clear_rate=_known_mean(rewards, "l1_clear"),
            l2_clear_rate=_known_mean(rewards, "l2_clear"),
            l3_clear_rate=_known_mean(rewards, "l3_clear"),
            hard_ladder_score=_mean([float(row["reward"]) for row in rewards]),
            horizon_index=_known_mean(rewards, "horizon_index"),
            correctness_rate=_known_mean(rewards, "correctness"),
            clear_version=clear_version, cohort_id=rewards[0]["cohort_id"],
            policy_binding=binding,
            available_tasks={key: tuple(sorted(row["task"] for row in rewards
                                               if row[key] is not None)) for key in keys},
            tasks=tuple(sorted(row["task"] for row in rewards)),
            clear_counts={level: sum(row[level + "_clear"] is True for row in rewards)
                          for level in ("l1", "l2", "l3")},
        )
    if cohort_id is not None:
        raise ClearResultsError("Legacy records do not carry a verified cohort identity")
    if any("clear_policy" in row or "clear_snapshot" in row or "schema_version" in row
           for row in rewards):
        raise ClearResultsError("Versioned clear records require their exact policy selector")
    if not rewards:
        return LadderSummary(0, 0, 0, 0, 0, 0, 0)
    return LadderSummary(
        n_tasks=len(rewards),
        l1_clear_rate=_mean([float(r.get("l1_clear", 0)) for r in rewards]),
        l2_clear_rate=_mean([float(r.get("l2_clear", 0)) for r in rewards]),
        l3_clear_rate=_mean([float(r.get("l3_clear", 0)) for r in rewards]),
        hard_ladder_score=_mean([float(r.get("reward", 0.0)) for r in rewards]),
        horizon_index=_mean([float(r.get("horizon_index", 0.0)) for r in rewards]),
        correctness_rate=_mean([float(r.get("correctness", 0)) for r in rewards]),
    )


def search_lift(off: LadderSummary, on: LadderSummary) -> dict[str, float | None]:
    """Search-On minus Search-Off, per headline metric."""
    if off.clear_version != on.clear_version or off.policy_binding != on.policy_binding:
        raise ClearResultsError("Search lift requires the same clear policy binding")
    if off.clear_version != "legacy":
        if off.cohort_id != on.cohort_id or off.tasks != on.tasks:
            raise ClearResultsError("Search lift requires the same declared task cohort")
        if off.available_tasks != on.available_tasks:
            raise ClearResultsError("Search lift requires matching available decision cohorts")
    def difference(left: float | None, right: float | None) -> float | None:
        return round(right - left, 4) if left is not None and right is not None else None

    return {
        "hard_ladder_score_lift": difference(off.hard_ladder_score, on.hard_ladder_score),
        "l2_clear_rate_lift": difference(off.l2_clear_rate, on.l2_clear_rate),
        "l3_clear_rate_lift": difference(off.l3_clear_rate, on.l3_clear_rate),
        "horizon_index_lift": difference(off.horizon_index, on.horizon_index),
    }


def load_rewards(jobs_dir: str | Path, *, clear_version: str = "legacy",
                 cohort_id: str | None = None) -> list[dict]:
    """Read legacy jobs or exactly one versioned export selected by policy name.

    Strict mode takes an export file, not an unfiltered directory of trials.
    Native snapshots enter through reviewed export manifests as well. A corrupt
    or missing strict export raises; it never requests legacy fallback.
    """
    jobs_dir = Path(jobs_dir)
    if clear_version != "legacy":
        if not jobs_dir.is_file():
            raise ClearResultsError("Strict aggregation requires one explicit clear-results JSON file")
        return read_clear_results(jobs_dir, clear_version=clear_version,
                                  cohort_id=cohort_id)["records"]
    if cohort_id is not None:
        raise ClearResultsError("Legacy jobs do not carry a verified cohort identity")
    if jobs_dir.is_file():
        raise ClearResultsError("Legacy aggregation expects a jobs directory")
    rewards = []
    for p in sorted(jobs_dir.rglob("verifier/reward.json")):
        try:
            reward = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(reward, dict):
            continue
        try:
            detail = json.loads(p.with_name("reward_detail.json").read_text())
        except (json.JSONDecodeError, OSError):
            detail = {}
        if isinstance(detail, dict):
            detail.pop("reward", None)
            reward = detail | reward
        if (p.with_name("clear_snapshot.json").exists()
                or p.with_name("clear_unavailable.json").exists()
                or p.with_name("scientific_output").exists()
                or "clear_policy" in reward or "clear_snapshot" in reward):
            raise ClearResultsError(f"Versioned native result requires its exact policy export: {p}")
        rewards.append(reward)
    return rewards
