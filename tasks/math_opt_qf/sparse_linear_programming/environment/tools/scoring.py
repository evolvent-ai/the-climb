"""Certified shifted-log credit and standard LP benchmark timing summaries."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping


TARGETS = (1e-6,)
TRACKS = ("real", "fresh")
SHIFT_SECONDS = 10.0


def attempt_score(
    runtime_seconds: float,
    cap_seconds: float,
    *,
    certificate_passed: bool,
    shift_seconds: float = SHIFT_SECONDS,
) -> float:
    runtime = float(runtime_seconds)
    cap = float(cap_seconds)
    shift = float(shift_seconds)
    if (
        not certificate_passed
        or not math.isfinite(runtime)
        or runtime < 0.0
        or runtime >= cap
        or not math.isfinite(cap)
        or cap <= 0.0
        or not math.isfinite(shift)
        or shift <= 0.0
    ):
        return 0.0
    value = 1.0 - math.log1p(runtime / shift) / math.log1p(cap / shift)
    return min(1.0, max(0.0, value))


def instance_score(attempts: Mapping[float, float]) -> float:
    try:
        normalized = {float(target): float(value) for target, value in attempts.items()}
    except (TypeError, ValueError) as error:
        raise ValueError("instance target scores must be numeric") from error
    if set(normalized) != set(TARGETS):
        raise ValueError("instance must contain exactly the frozen accuracy target")
    values = [normalized[target] for target in TARGETS]
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
        raise ValueError("attempt scores must be finite and in [0, 1]")
    return sum(values) / len(values)


def target_scores(attempts: Iterable[Mapping[str, object]]) -> dict[float, float]:
    """Average every timing repetition, retaining failures as zero credit."""
    grouped: dict[float, list[float]] = defaultdict(list)
    for attempt in attempts:
        grouped[float(attempt["target"])].append(float(attempt["score"]))
    if set(grouped) != set(TARGETS) or len({len(values) for values in grouped.values()}) != 1:
        raise ValueError("each accuracy target requires the same positive repetition count")
    scores = {target: sum(values) / len(values) for target, values in grouped.items()}
    instance_score(scores)
    return scores


def aggregate_instances(records: Iterable[Mapping[str, object]]) -> dict[str, object]:
    """Average instances within profiles, then profiles within equal-weight tracks."""

    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        track = str(record.get("track"))
        profile = str(record.get("profile"))
        attempts = record.get("attempt_scores")
        if track not in TRACKS or not profile or not isinstance(attempts, Mapping):
            raise ValueError("record has invalid track, profile, or attempt scores")
        grouped[track][profile].append(instance_score(attempts))
    if set(grouped) != set(TRACKS):
        raise ValueError("both real and fresh tracks are required")

    profile_scores: dict[str, dict[str, float]] = {}
    track_scores: dict[str, float] = {}
    for track in TRACKS:
        if not grouped[track]:
            raise ValueError(f"track {track} has no structural profiles")
        profile_scores[track] = {
            profile: sum(values) / len(values)
            for profile, values in sorted(grouped[track].items())
        }
        track_scores[track] = sum(profile_scores[track].values()) / len(
            profile_scores[track]
        )
    return {
        "overall": 0.5 * track_scores["real"] + 0.5 * track_scores["fresh"],
        "tracks": track_scores,
        "profiles": profile_scores,
    }


def benchmark_statistics(records: Iterable[Mapping[str, object]]) -> dict[str, object]:
    """Report solved counts and SGM10, charging every miss its actual cap.

    These unweighted diagnostic timings complement the profile-balanced score.
    Each target has its own table, as in LP time-to-accuracy studies.
    """

    groups: dict[str, list[Mapping[str, object]]] = {"overall": []}
    for record in records:
        track = str(record["track"])
        if track not in TRACKS:
            raise ValueError("unknown benchmark track")
        for attempt in record["attempts"]:
            groups["overall"].append(attempt)
            groups.setdefault(track, []).append(attempt)
    tables = {}
    for group, attempts in groups.items():
        table = {}
        for target in TARGETS:
            selected = [a for a in attempts if float(a["target"]) == target]
            if not selected:
                raise ValueError("benchmark table requires every target")
            logs, solved = [], 0
            for attempt in selected:
                cap = float(attempt["wall_cap_seconds"])
                elapsed = float(attempt["elapsed_seconds"])
                if not math.isfinite(cap) or cap <= 0:
                    raise ValueError("benchmark cap must be finite and positive")
                passed = (attempt["certificate_passed"] is True
                          and math.isfinite(elapsed) and 0 <= elapsed < cap)
                solved += int(passed)
                logs.append(math.log(SHIFT_SECONDS + (elapsed if passed else cap)))
            table[str(target)] = {
                "attempts": len(selected), "solved": solved,
                "sgm10_seconds": math.exp(sum(logs) / len(logs)) - SHIFT_SECONDS,
            }
        tables[group] = table
    return tables
