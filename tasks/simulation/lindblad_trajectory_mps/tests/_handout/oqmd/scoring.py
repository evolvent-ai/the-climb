"""The scored metric E (public definition; the grader owns the authoritative copy).

For each scored point ``p = (case, observable, t > 0)``

    z_p = ((prediction_p - reference_p) / 2)^2

is averaged in this exact order: over the positive output times of one
observable, then over the observables of one case, then over the two cases of a
physical group, and the group NRMSE is the square root of that; ``E`` is the
unweighted mean of the three group NRMSEs. **Lower is better**, and every legal
physical output gives ``E`` in ``[0, 1]``.

``t = 0`` only checks conventions and is never scored.

Any of missing/misshaped output, a non-finite value, a Pauli expectation outside
``[-1-1e-6, 1+1e-6]``, a work/method violation, timeout or OOM makes the whole
submission invalid, which scores ``E = 1``.
"""
from __future__ import annotations

import math

INVALID_SCORE = 1.0
RANGE_TOL = 1e-6


class Invalid(Exception):
    """Carries the failure category reported by the coarse feedback channel."""

    def __init__(self, category: str, detail: str = ""):
        super().__init__(detail or category)
        self.category = category
        self.detail = detail


def _index(cases):
    return {c["id"]: c for c in cases}


def score_panel(predictions, references):
    """Return ``{"E", "groups", "cases", "n_points"}`` or raise :class:`Invalid`."""
    pred = _index(predictions)
    ref = _index(references)
    per_case = {}
    for case_id, rcase in ref.items():
        pcase = pred.get(case_id)
        if pcase is None:
            raise Invalid("interface", f"case {case_id} missing from predictions")
        if list(pcase.get("observables", [])) != list(rcase["observables"]):
            raise Invalid("interface", f"case {case_id} observable set mismatch")
        rtimes = [round(float(t), 9) for t in rcase["times"]]
        ptimes = [round(float(t), 9) for t in pcase.get("times", [])]
        if ptimes != rtimes:
            raise Invalid("interface", f"case {case_id} output grid mismatch")
        rvals = rcase["values"]
        pvals = pcase.get("values", [])
        if len(pvals) != len(rvals):
            raise Invalid("interface", f"case {case_id} row count mismatch")
        n_obs = len(rcase["observables"])
        acc = [0.0] * n_obs
        n_t = len(rvals) - 1
        if n_t <= 0:
            raise Invalid("interface", f"case {case_id} has no scored time points")
        for k in range(1, len(rvals)):
            prow = pvals[k]
            rrow = rvals[k]
            if len(prow) != n_obs:
                raise Invalid("interface", f"case {case_id} row width mismatch")
            for o in range(n_obs):
                v = float(prow[o])
                if not math.isfinite(v):
                    raise Invalid("nonfinite", f"case {case_id} observable {o}")
                if abs(v) > 1.0 + RANGE_TOL:
                    raise Invalid("physical_range",
                                  f"case {case_id} observable {o} = {v}")
                acc[o] += ((v - float(rrow[o])) / 2.0) ** 2
        per_case[case_id] = {
            "group": rcase["group"],
            "mean_z": sum(a / n_t for a in acc) / n_obs,
            "n_points": n_obs * n_t,
        }

    groups = {}
    for case_id, info in per_case.items():
        groups.setdefault(info["group"], []).append(info["mean_z"])
    if not groups:
        raise Invalid("interface", "no scored cases")
    group_scores = {g: math.sqrt(sum(v) / len(v)) for g, v in groups.items()}
    e = sum(group_scores.values()) / len(group_scores)
    return {
        "E": e,
        "groups": group_scores,
        "cases": {k: v["mean_z"] for k, v in per_case.items()},
        "n_points": sum(v["n_points"] for v in per_case.values()),
    }


# Upper edges of the eight ordinal feedback bands, lowest first.
#
# loop-test reports the band of E with these same edges.
DEFAULT_BAND_EDGES = (0.00936, 0.01024, 0.01112, 0.01205, 0.01273, 0.01323, 0.01383, 1.01)


def error_band(e: float, edges=None) -> int:
    """Ordinal band index of ``E`` (0 = best). The only error detail ever fed back."""
    edges = tuple(edges) if edges else DEFAULT_BAND_EDGES
    for k, hi in enumerate(edges):
        if e < hi:
            return k
    return len(edges) - 1


RUNTIME_BUCKETS = ("<60%", "60-85%", "85-100%")


def runtime_bucket(wall_sec: float, limit_sec: float) -> int:
    frac = wall_sec / limit_sec if limit_sec > 0 else 1.0
    if frac < 0.60:
        return 0
    if frac < 0.85:
        return 1
    return 2


FAILURE_CATEGORIES = ("interface", "nonfinite", "physical_range",
                      "method_budget", "timeout", "oom", "runtime")


def failure_code(category: str) -> int:
    try:
        return FAILURE_CATEGORIES.index(category) + 1
    except ValueError:
        return len(FAILURE_CATEGORIES)
