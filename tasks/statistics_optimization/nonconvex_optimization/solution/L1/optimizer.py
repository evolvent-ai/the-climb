"""L1 reference: single-start bounded L-BFGS-B with the shared budget."""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize


class BudgetStop(Exception):
    pass


def optimize(oracle, bounds, budget: int, seed: int, config: dict) -> np.ndarray:
    del seed, config
    dimension = len(bounds)
    deadline = time.perf_counter() + 0.94 * {640: 60.0, 2560: 120.0, 10240: 210.0}[dimension]
    best_x = np.zeros(dimension, dtype=np.float64)
    best_value = float("inf")
    calls = 0

    def objective(x):
        nonlocal best_x, best_value, calls
        if calls >= budget or time.perf_counter() >= deadline:
            raise BudgetStop
        point = np.asarray(x, dtype=np.float64)
        value, gradient = oracle.query(point)
        calls += 1
        if np.isfinite(value) and value < best_value:
            best_value, best_x = float(value), point.copy()
        return float(value), np.asarray(gradient, dtype=np.float64)

    try:
        minimize(
            objective,
            best_x,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={
                "maxfun": budget,
                "maxiter": budget,
                "maxcor": 50,
                "maxls": 20,
                "ftol": 1e-12,
                "gtol": 1e-8,
            },
        )
    except BudgetStop:
        pass
    return best_x
