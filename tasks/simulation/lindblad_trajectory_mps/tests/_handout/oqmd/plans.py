"""Schema for the four plan objects a policy may return, and their validators.

The policy process can return *only* these shapes; anything else invalidates the
submission. Validation happens inside the worker, which owns the state — the
policy never touches a tensor and has no result channel.
"""
from __future__ import annotations

import math

from .updaters import DIRECTIONS, UPDATER_IDS

ORDERS = ("CDS", "CSD", "DCS", "DSC", "SCD", "SDC")
COUPLINGS = ("INDEPENDENT", "PAIR_CRN", "PAIR_ANTITHETIC")
ESTIMATORS = ("MEAN", "MARTINGALE_CV", "RAO_BLACKWELL_CHANNEL")

BETA_ABS_MAX = 10.0


class PlanError(ValueError):
    """A policy returned something outside the frozen schema."""


def validate_macro_plan(obj):
    if not isinstance(obj, dict):
        raise PlanError("MacroPlan must be an object")
    out = {}
    use_sampling = obj.get("use_sampling")
    if not isinstance(use_sampling, bool):
        raise PlanError("MacroPlan.use_sampling must be a bool")
    out["use_sampling"] = use_sampling
    for field, allowed in (("direction", DIRECTIONS),
                           ("primary_order", ORDERS),
                           ("transient_order", ORDERS),
                           ("coupling", COUPLINGS)):
        value = obj.get(field)
        if value not in allowed:
            raise PlanError(f"MacroPlan.{field}={value!r} not in {allowed}")
        out[field] = value
    return out


def validate_updater(obj):
    if obj not in UPDATER_IDS:
        raise PlanError(f"UpdaterId {obj!r} not in {UPDATER_IDS}")
    return obj


def validate_unravelling(obj):
    if not isinstance(obj, dict):
        raise PlanError("UnravellingPlan must be an object")
    kind = obj.get("kind")
    if kind == "HADAMARD_FIRST2":
        return {"kind": "HADAMARD_FIRST2"}
    if kind == "CHANNELWISE":
        ids = obj.get("ids")
        if not isinstance(ids, (list, tuple)) or not ids:
            raise PlanError("CHANNELWISE.ids must be a non-empty list")
        return {"kind": "CHANNELWISE", "ids": [str(x) for x in ids]}
    raise PlanError(f"UnravellingPlan.kind={kind!r} is not in the registry")


def validate_estimator(obj, n_observables: int, rb_allowed: bool):
    if not isinstance(obj, dict):
        raise PlanError("EstimatorPlan must be an object")
    kind = obj.get("kind")
    if kind == "MEAN":
        return {"kind": "MEAN"}
    if kind == "RAO_BLACKWELL_CHANNEL":
        if not rb_allowed:
            raise PlanError(
                "RAO_BLACKWELL_CHANNEL is legal only on the terminal stochastic "
                "decision of a requested transient branch")
        return {"kind": "RAO_BLACKWELL_CHANNEL"}
    if kind == "MARTINGALE_CV":
        beta = obj.get("beta")
        if not isinstance(beta, (list, tuple)) or len(beta) != n_observables:
            raise PlanError(
                f"MARTINGALE_CV.beta must have one entry per requested handle "
                f"({n_observables})")
        vals = []
        for b in beta:
            try:
                fb = float(b)
            except (TypeError, ValueError):
                raise PlanError("MARTINGALE_CV.beta entries must be numbers")
            if not math.isfinite(fb) or abs(fb) > BETA_ABS_MAX:
                raise PlanError(
                    f"MARTINGALE_CV.beta entries must be finite and within "
                    f"+-{BETA_ABS_MAX}")
            vals.append(fb)
        return {"kind": "MARTINGALE_CV", "beta": vals}
    raise PlanError(f"EstimatorPlan.kind={kind!r} not in {ESTIMATORS}")
