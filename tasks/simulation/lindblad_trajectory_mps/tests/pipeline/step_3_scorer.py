#!/usr/bin/env python3
"""Authoritative metric and work-integrity checks. Runs no agent code.

``E`` is the only score. For each scored point ``p = (case, observable, t > 0)``

    z_p = ((prediction_p - reference_p) / 2)^2

is averaged over an observable's positive output times, then over a case's
observables, then over the two cases of a physical group; the group NRMSE is the
square root of that, and ``E`` is the unweighted mean of the three group NRMSEs.
Lower is better; every legal physical output lands in ``[0, 1]``.

The submission is INVALID (``E = 1``) when output is missing or misshaped, any
value is non-finite, any Pauli expectation leaves ``[-1-1e-6, 1+1e-6]``, the
work meter shows the run left the legal family (a bond above ``chi_max``, the
wrong identity count, transient branches without the sampling schedule), or the
panel timed out or ran out of memory.

This module is a deliberate second implementation of ``oqmd/scoring.py``: the
agent-visible copy is for development, this one decides the score.
"""
from __future__ import annotations

import math

INVALID_SCORE = 1.0
RANGE_TOL = 1e-6

FAILURE_CATEGORIES = ("interface", "nonfinite", "physical_range",
                      "method_budget", "timeout", "oom", "runtime")

# Upper edges of the eight ordinal feedback bands, LOWEST first. These are cut
# to the panel's measured error range (tests/ladder/spec.json#error_bands is the
# authoritative copy); the decade-scale default would put every rung in one
# bucket and make the feedback channel useless.
DEFAULT_BAND_EDGES = (0.00936, 0.01024, 0.01112, 0.01205, 0.01273, 0.01323, 0.01383, 1.01)


class Invalid(Exception):
    def __init__(self, category: str, detail: str = ""):
        super().__init__(detail or category)
        self.category = category if category in FAILURE_CATEGORIES else "runtime"
        self.detail = detail


def error_band(e: float, edges=None) -> int:
    """Ordinal band of ``E`` (0 = best). The only error detail ever fed back."""
    edges = tuple(edges) if edges else DEFAULT_BAND_EDGES
    for k, hi in enumerate(edges):
        if e < hi:
            return k
    return len(edges) - 1


N_BANDS = len(DEFAULT_BAND_EDGES)


def runtime_bucket(wall_sec: float, limit_sec: float) -> int:
    frac = (wall_sec / limit_sec) if limit_sec > 0 else 1.0
    if frac < 0.60:
        return 0
    return 1 if frac < 0.85 else 2


def failure_code(category: str) -> int:
    try:
        return FAILURE_CATEGORIES.index(category) + 1
    except ValueError:
        return len(FAILURE_CATEGORIES)


def check_work(case: dict, result: dict) -> None:
    """Reject a run that left the legal trajectory-MPS family."""
    meter = result.get("meter") or {}
    chi_max = int(case.get("chi_max", 8))
    max_bond = int(meter.get("max_bond", 0))
    if max_bond > chi_max:
        raise Invalid("method_budget",
                      f"case {case['id']}: bond dimension {max_bond} > {chi_max}")
    n_ident = int(case["n_identities"])
    if not result.get("use_sampling", False) and int(
            meter.get("transient_branches", 0)) != 0:
        raise Invalid("method_budget",
                      f"case {case['id']}: transient branches without sampling")
    n_steps = int(round(float(case["T"]) / float(case["dt"])))
    expected_coherent = (n_ident * n_steps if not result.get("use_sampling")
                         else None)
    got = int(meter.get("coherent_calls", -1))
    if expected_coherent is not None and got != expected_coherent:
        raise Invalid("method_budget",
                      f"case {case['id']}: {got} coherent calls, expected "
                      f"{expected_coherent}")
    if got <= 0:
        raise Invalid("method_budget", f"case {case['id']}: no coherent updates")


def score_panel(result: dict, references, cases) -> dict:
    """Score a predictions document against the hidden reference arrays."""
    status = result.get("status", "runtime")
    if status != "ok":
        raise Invalid(status if status in FAILURE_CATEGORIES else "runtime",
                      result.get("error", "")[:400])
    pred = {c["id"]: c for c in result.get("cases", [])}
    ref = {c["id"]: c for c in references}
    spec = {c["id"]: c for c in cases}
    per_case = {}
    for case_id, rcase in ref.items():
        pcase = pred.get(case_id)
        if pcase is None:
            raise Invalid("interface", f"case {case_id} missing from predictions")
        check_work(spec[case_id], pcase)
        if list(pcase.get("observables", [])) != list(rcase["observables"]):
            raise Invalid("interface", f"case {case_id} observable set mismatch")
        rtimes = [round(float(t), 9) for t in rcase["times"]]
        ptimes = [round(float(t), 9) for t in pcase.get("times", [])]
        if ptimes != rtimes:
            raise Invalid("interface", f"case {case_id} output grid mismatch")
        rvals, pvals = rcase["values"], pcase.get("values", [])
        if len(pvals) != len(rvals):
            raise Invalid("interface", f"case {case_id} row count mismatch")
        n_obs = len(rcase["observables"])
        n_t = len(rvals) - 1
        if n_t <= 0:
            raise Invalid("interface", f"case {case_id} has no scored time points")
        acc = [0.0] * n_obs
        for k in range(1, len(rvals)):
            prow, rrow = pvals[k], rvals[k]
            if len(prow) != n_obs:
                raise Invalid("interface", f"case {case_id} row width mismatch")
            for o in range(n_obs):
                try:
                    v = float(prow[o])
                except (TypeError, ValueError):
                    raise Invalid("interface", f"case {case_id} non-numeric output")
                if not math.isfinite(v):
                    raise Invalid("nonfinite", f"case {case_id} observable {o}")
                if abs(v) > 1.0 + RANGE_TOL:
                    raise Invalid("physical_range",
                                  f"case {case_id} observable {o} = {v}")
                acc[o] += ((v - float(rrow[o])) / 2.0) ** 2
        per_case[case_id] = {"group": rcase["group"],
                             "mean_z": sum(a / n_t for a in acc) / n_obs,
                             "n_points": n_obs * n_t}

    groups = {}
    for case_id, info in per_case.items():
        groups.setdefault(info["group"], []).append(info["mean_z"])
    if not groups:
        raise Invalid("interface", "no scored cases")
    group_scores = {g: math.sqrt(sum(v) / len(v)) for g, v in groups.items()}
    e = sum(group_scores.values()) / len(group_scores)
    if not math.isfinite(e):
        raise Invalid("nonfinite", "aggregate score is not finite")
    return {
        "E": min(1.0, max(0.0, e)),
        "groups": group_scores,
        "cases": {k: v["mean_z"] for k, v in per_case.items()},
        "n_points": sum(v["n_points"] for v in per_case.values()),
        "wall_sec": float(result.get("wall_sec", 0.0)),
    }
