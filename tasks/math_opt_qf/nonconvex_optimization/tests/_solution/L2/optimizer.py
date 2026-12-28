"""Clean maintained TNC with an optional single fixed uniform-box restart."""

import time

import numpy as np
from scipy.optimize import minimize


class BudgetStop(Exception):
    pass


def optimize(oracle, bounds, budget: int, seed: int, config: dict) -> np.ndarray:
    restart = config.get("restart", False)
    if not isinstance(restart, bool):
        raise ValueError("restart must be a boolean")
    dimension = len(bounds)
    started = time.perf_counter()
    deadline = started + 0.94 * {640: 60.0, 2560: 120.0, 10240: 210.0}[dimension]
    best_x = np.zeros(dimension)
    best_value = float("inf")
    calls = 0

    def objective(x):
        nonlocal calls, best_x, best_value
        if calls >= budget or time.perf_counter() >= deadline:
            raise BudgetStop
        value, gradient = oracle.query(x)
        calls += 1
        if np.isfinite(value) and value < best_value:
            best_x, best_value = np.asarray(x).copy(), float(value)
        return value, gradient

    try:
        point = best_x
        for phase in range(2):
            options = {"maxfun": budget - calls, "maxCGit": 50, "eta": 0.5,
                       "ftol": 1e-15, "gtol": 1e-11}
            if phase:
                options["xtol"] = 0.0
            result = minimize(objective, point, method="TNC", jac=True,
                              bounds=bounds, options=options)
            if (int(result.status) != 2 or phase or calls >= budget
                    or time.perf_counter() >= deadline):
                break
            point = np.asarray(result.x, dtype=float).copy()

        if (restart and int(result.status) in (0, 1, 2)
                and np.isfinite(result.fun) and float(result.fun) > 1e-8
                and calls < budget and time.perf_counter() < deadline):
            lower, upper = np.asarray(bounds, dtype=float).T
            point = np.random.default_rng(seed).uniform(lower, upper)
            minimize(objective, point, method="TNC", jac=True, bounds=bounds,
                     options={"maxfun": budget - calls, "maxCGit": 50, "eta": 0.5,
                              "ftol": 1e-15, "gtol": 1e-11, "xtol": 0.0})
    except BudgetStop:
        pass
    return best_x
