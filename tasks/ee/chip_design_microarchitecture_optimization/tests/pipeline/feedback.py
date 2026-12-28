"""The proposal's exact flat, aggregate loop-test response."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .step_3_scorer import Calibration, Point, checked_point


@dataclass(frozen=True)
class TestResult:
    ok: bool
    failure_class: str = "none"

    def __post_init__(self) -> None:
        if self.failure_class not in {"none", "build", "correctness", "timeout"}:
            raise ValueError("Invalid test failure class")
        if self.ok != (self.failure_class == "none"):
            raise ValueError("Inconsistent test result")


@dataclass(frozen=True)
class PhysicalResult:
    # Costs are present only after all required physical checks have passed.
    costs: Point | None
    timed_out: bool = False

    def __post_init__(self) -> None:
        if self.costs is not None:
            checked_point(self.costs, positive=True)
            if self.timed_out:
                raise ValueError("A timed-out physical flow cannot be valid")


def cycle_ratio_geomean(candidate_cycles: dict, baseline_cycles: dict[int, int]) -> float:
    """Geometric mean of candidate/baseline total_cycles across calibrated sizes."""
    if not isinstance(candidate_cycles, dict) or not baseline_cycles:
        raise ValueError("Candidate and baseline cycle counts are required")
    by_size: dict[int, int] = {}
    for key, entry in candidate_cycles.items():
        size = key if type(key) is int else int(key) if isinstance(key, str) and key.isdigit() else None
        if size is None or size in by_size or not isinstance(entry, dict):
            raise ValueError("Malformed candidate cycle counts")
        total = entry.get("total_cycles")
        if type(total) is not int or total <= 0:
            raise ValueError("Candidate total_cycles must be a positive integer")
        by_size[size] = total
    if set(by_size) != set(baseline_cycles):
        raise ValueError("Candidate cycles must cover every calibrated broadcast size")
    log_sum = math.fsum(math.log(by_size[size] / baseline_cycles[size])
                        for size in sorted(baseline_cycles))
    return math.exp(log_sum / len(baseline_cycles))


def summarize(test: TestResult, physical: tuple[PhysicalResult, ...],
              calibration: Calibration, *, wall_time_s: float, peak_memory_gib: float,
              cycle_ratio: float | None = None) -> dict:
    for value in (wall_time_s, peak_memory_gib):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("Resource measurements must be finite and nonnegative")
    if len(physical) > 5 or (physical and not test.ok):
        raise ValueError("Physical evaluation requires passed tests and at most five points")
    if test.ok:
        if type(cycle_ratio) not in (int, float) or not math.isfinite(cycle_ratio) or cycle_ratio <= 0:
            raise ValueError("Passed tests require a positive finite cycle ratio")
    elif cycle_ratio is not None:
        raise ValueError("Failed tests cannot supply cycle ratio")
    scored: list[Point] = []
    raw_delays: list[float] = []
    for point in physical:
        if point.costs is None:
            continue
        raw_delays.append(float(point.costs[1]))
        scored.append((point.costs[0], float(point.costs[1]) * float(cycle_ratio), point.costs[2]))
    if not test.ok:
        failure = test.failure_class
    elif scored:
        failure = "none"
    else:
        failure = "timeout" if any(point.timed_out for point in physical) else "physical"
    result = {"score": calibration.score(scored), "testbench_ok": test.ok,
              "physical_ok": bool(scored), "failure_class": failure, "valid_points": len(scored),
              "cycle_ratio_geomean": float(cycle_ratio) if test.ok else None}
    normalized = calibration.normalize(scored)
    for axis, name in enumerate(("area", "delay", "link")):
        values = [point[axis] for point in normalized]
        result[f"{name}_min"] = min(values) if values else None
        result[f"{name}_max"] = max(values) if values else None
    result["raw_delay_ps_min"] = min(raw_delays) if raw_delays else None
    result["raw_delay_ps_max"] = max(raw_delays) if raw_delays else None
    result.update(wall_time_s=wall_time_s, peak_memory_gib=peak_memory_gib)
    return result
