"""Asynchronous Bayesian optimization of the active evaluator's PPA front.

Each invocation starts from an empty history. A global route can motivate an
implementation request. Only the evaluator can measure a completed design.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from .task_domain import Point, Space, distance, nondominated
from .task_glm_b import Improvement, Surrogate

LOW = "grt"
HIGH = "post_route"
OBJECTIVES = ("delay_ns", "power_mw", "area_um2")


@dataclass
class Observation:
    point: Point
    kind: str
    status: str
    cost: np.ndarray | None
    seconds: float


def metric_vector(metrics: dict | None) -> np.ndarray | None:
    if not metrics or any(type(metrics.get(name)) not in (int, float) for name in OBJECTIVES):
        return None
    values = np.asarray([metrics[name] for name in OBJECTIVES], dtype=float)
    return values if np.isfinite(values).all() and (values > 0).all() else None


def neighbors(left, right):
    """Radial weights in standardized lattice coordinates."""
    return np.exp(-0.5 * distance(left.values, right.values) / np.sqrt(left.values.shape[1]))


class Search:
    """Maintain a common PPA model and separate feasibility and time estimates."""

    def __init__(self, settings, evaluator, wall):
        self.space = Space(evaluator.domain, np.random.default_rng(evaluator.seed))
        self.limits = evaluator.limits
        self.baseline = metric_vector(evaluator.baseline)
        if self.baseline is None:
            raise ValueError("A measured, positive baseline is required")
        self.start_wall = max(1.0, wall)
        self.count = int(settings.get("candidate_pool", 512))
        self.low_share = float(settings.get("scout_fraction", 0.5))
        # Initial estimates depend on the public per-job cap. Each stage
        # updates them using its own wall times as soon as jobs finish.
        self.time_prior = {HIGH: self.limits["per_job_sec"] / 2, LOW: self.limits["per_job_sec"] / 6}
        self.design = deque(self.space.initial_design())
        self.rows: list[Observation] = []
        self.pending: dict[str, tuple[str, Point]] = {}
        self.seen: dict[str, set[Point]] = {LOW: set(), HIGH: set()}
        self.model: Surrogate | None = None
        self.clocks = {}

    def tell(self, job_id: str, record: dict) -> None:
        kind, point = self.pending.pop(job_id)
        status = record.get("status", "failed")
        cost = metric_vector(record.get("metrics")) if status == "ok" else None
        seconds = max(0.01, float(record.get("wall_sec", self.time_prior[kind])))
        self.rows.append(Observation(point, kind, status, cost, seconds))
        self.model = None
        self.clocks.pop(kind, None)

    def refresh(self) -> Surrogate:
        if self.model is not None:
            return self.model
        self.samples = [(row.point, row.kind, 100 * row.cost / self.baseline)
                        for row in self.rows if row.cost is not None]
        # The default is a training prior until measured. It enters the
        # acquisition front only after a successful fresh implementation.
        training = self.samples.copy()
        if not any(k == HIGH and p == self.space.default for p, k, _ in training):
            training.append((self.space.default, HIGH, np.full(3, 100.0)))
        self.model = Surrogate(self.space, training)
        self.parents = [self.space.default]
        for fidelity in (HIGH, LOW):
            data = [(p, cost) for p, kind, cost in self.samples if kind == fidelity]
            if data:
                points, values = zip(*data)
                self.parents.extend(points[i] for i in nondominated(values))
        self.parents = list(dict.fromkeys(self.parents))
        return self.model

    def durations(self, kind, geometry=None):
        """Fit log seconds by ridge regression and learn the predictive time spread."""
        if kind not in self.clocks:
            rows = [row for row in self.rows if row.kind == kind and row.status in
                    {"ok", "hold_failed", "antenna_failed", "drc_failed", "timeout"}]
            center = np.log(self.time_prior[kind])
            offset, coefficients = 0.0, None
            spread = 0.5
            if rows:
                y = np.log([row.seconds for row in rows])
                center = (center + len(y) * np.median(y)) / (1 + len(y))
                inputs = self.space.geometry([row.point for row in rows]).values
                offset = inputs.mean(axis=0)
                x = inputs - offset
                coefficients = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (y - center))
                error = y - center - x @ coefficients
                spread = np.sqrt((spread**2 + error @ error) / (1 + len(y)))
            self.clocks[kind] = np.exp(center), offset, coefficients, spread
        typical, offset, coefficients, _ = self.clocks[kind]
        if geometry is None:
            return typical
        if coefficients is None:
            return np.full(len(geometry.values), typical)
        effect = (geometry.values - offset) @ coefficients
        return typical * np.exp(np.clip(effect, -np.log(2), np.log(2)))

    def completion_probability(self, kind, available, seconds):
        allowed = np.clip(available, 0.01, self.limits["per_job_sec"])
        return ndtr(np.log(allowed / seconds) / self.clocks[kind][-1])

    def reliability(self, geometry, trusted_low):
        """Estimate success rates from weighted outcomes with a uniform Beta prior."""
        chance = np.ones(len(geometry.values))
        for kind in (LOW, HIGH):
            rows = [row for row in self.rows if row.kind == kind]
            inputs = self.space.geometry([row.point for row in rows])
            weights = neighbors(inputs, geometry)
            valid = np.array([row.cost is not None for row in rows], dtype=float)
            probability = (1 + valid @ weights) / (2 + weights.sum(axis=0))
            if kind == LOW:
                probability = np.where(trusted_low, 1.0, probability)
            chance *= probability
        return chance

    def projected_front(self):
        """For acquisition only, add conservative forecasts of unfinished implementations."""
        model = self.refresh()
        front = [cost for _, kind, cost in self.samples if kind == HIGH]
        pending = [point for kind, point in self.pending.values() if kind == HIGH]
        if pending:
            mean, deviation = model.predict(self.space.geometry(pending))
            front.extend(mean + 0.5 * deviation)
        return front

    def choose_kind(self, remaining):
        """Reduce the target share of screening time as the deadline approaches."""
        wall = remaining["wall_sec"]
        low_time, high_time = self.durations(LOW), self.durations(HIGH)
        if not remaining[HIGH]:
            if self.limits["max_post_route"] == 0 and remaining[LOW]:
                return LOW
            return None
        fastest = min([high_time] + [r.seconds for r in self.rows
                                    if r.kind == HIGH and r.cost is not None])
        if self.seen[HIGH] and wall < fastest / 2:
            return None
        if not remaining[LOW] or wall <= low_time + high_time:
            return HIGH
        ready = any(row.kind == LOW and row.cost is not None and row.point not in self.seen[HIGH]
                    for row in self.rows)
        if ready and not any(kind == HIGH for kind, _ in self.pending.values()):
            return HIGH
        fraction = self.low_share * (1 + min(1.0, wall / self.start_wall)) / 2
        work = {LOW: 0.0, HIGH: 0.0}
        for row in self.rows:
            work[row.kind] += row.seconds
        for kind, _ in self.pending.values():
            work[kind] += self.durations(kind)
        if work[LOW] < fraction * sum(work.values()):
            return LOW
        return HIGH

    def candidates(self, kind, usable):
        """Include every successful screen that can still be promoted."""
        pool = self.space.pool(self.count, self.parents)
        excluded = self.seen[kind].copy()
        if kind == LOW:
            excluded.update(self.seen[HIGH])
        else:
            excluded.update(self.seen[LOW].difference(usable))
            pool.extend(usable)
        return [p for p in dict.fromkeys(pool) if p not in excluded]

    def opening(self, remaining):
        """Only the public default is sent directly to post-route during initialization."""
        if remaining[HIGH] and self.space.default not in self.seen[HIGH]:
            return HIGH, self.space.default
        if not remaining[LOW] or not self.design:
            return None
        if self.limits["max_post_route"]:
            enough_time = remaining["wall_sec"] > self.durations(LOW) + self.durations(HIGH)
            if not remaining[HIGH] or not enough_time:
                return None
        return LOW, self.design.popleft()

    def ask(self, remaining: dict) -> tuple[str, Point] | None:
        initial = self.opening(remaining)
        if initial is not None:
            return initial
        kind = self.choose_kind(remaining)
        if kind is None:
            return None
        model = self.refresh()
        usable = dict.fromkeys(row.point for row in self.rows
                               if row.kind == LOW and row.cost is not None)
        points = self.candidates(kind, usable)
        if not points:
            return None
        geometry = self.space.geometry(points)
        known = np.array([p in usable for p in points])
        mean, dev, screen_dev = model.predict(geometry, with_screen=True)
        front = self.projected_front()
        wall = remaining["wall_sec"]
        if kind == LOW:
            # Compete with the existing screens. The conditional covariance
            # determines how much a global route could resolve.
            prospects = [p for p in usable if p not in self.seen[HIGH]]
            if prospects:
                forecast, uncertainty = model.predict(self.space.geometry(prospects))
                front.extend(forecast + 0.5 * uncertainty)
            width = screen_dev
        elif remaining[LOW] and wall > self.durations(HIGH) + self.durations(LOW):
            # For direct implementations, discount uncertainty we could
            # resolve via a cheap screen while there is time for both stages.
            residual = np.sqrt(np.maximum(0.0, dev**2 - screen_dev**2))
            width = np.where(known[:, None], dev, residual)
        else:
            width = dev
        gain = Improvement(front)(mean, width)
        seconds = self.durations(kind, geometry)
        probability = self.reliability(geometry, known)
        probability *= self.completion_probability(kind, wall, seconds)
        if kind == LOW and self.limits["max_post_route"]:
            full = self.durations(HIGH, geometry)
            probability *= self.completion_probability(HIGH, wall - seconds, full)
            seconds = seconds + full
        if self.pending:
            pending = self.space.geometry([point for _, point in self.pending.values()])
            probability *= 1 - neighbors(pending, geometry).max(axis=0)
        if not np.any(gain > 0):
            gain = width.sum(axis=1)
        return kind, points[int(np.argmax(gain * probability / seconds))]


def tune(config: dict, evaluator) -> None:
    """Admit single configurations up to the current slot and call limits."""
    remaining = evaluator.remaining().copy()
    search = Search(config, evaluator, remaining["wall_sec"])
    while remaining["wall_sec"] > 0:
        deadline = time.monotonic() + remaining["wall_sec"]
        slots = min(remaining["slots"], evaluator.limits["concurrency"] - len(search.pending))
        for _ in range(slots):
            remaining["wall_sec"] = deadline - time.monotonic()
            if remaining["wall_sec"] <= 0:
                return
            proposal = search.ask(remaining)
            if proposal is None or time.monotonic() >= deadline:
                break
            kind, point = proposal
            parameters = dict(zip(search.space.names, point))
            admitted = evaluator.evaluate([parameters], fidelity=kind)
            if not admitted:
                break
            job_id, = admitted
            search.seen[kind].add(point)
            search.pending[job_id] = (kind, point)
            remaining[kind] -= 1
        if not search.pending or time.monotonic() >= deadline:
            return
        completed = evaluator.wait(list(search.pending))
        if not completed:
            return
        for record in completed:
            search.tell(record["job_id"], record)
        remaining = evaluator.remaining().copy()
