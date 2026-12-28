"""Polish constrained estimates or use repeated line sweeps when fits are unreliable."""

from __future__ import annotations

import numpy as np

from .subspace import AffineSearch


def polished(problem, groups, rows, rhs, errors, threshold, center, steps):
    filtered = []
    values = []
    for mat, vals, err, idx in zip(rows, rhs, errors, groups):
        keep = (np.asarray(err) < threshold) & (np.abs(vals) < 9.0)
        filtered.append(np.array(mat).reshape(-1, len(idx))[keep])
        values.append(np.asarray(vals)[keep])
    sub = AffineSearch(
        problem, groups, filtered, values, center, np.sqrt(problem.axis**2 + 0.005**2)
    )
    problem.value_grad(sub.origin)
    return sub.minimize(steps)


def solve_ripple(problem, groups, traces):
    from .planes import (
        PlaneModel,
        candidates,
        make_sweep,
        refine_batch,
        slow_directions,
    )
    from .search import descent, hessian_scale

    base = descent(
        problem, problem.origin, hessian_scale(problem, problem.origin, problem.axis), 40
    )
    base = np.clip(base, -3.1, 3.1)
    model = PlaneModel(groups)
    slow = slow_directions(problem, groups, base)
    initial = slow
    for cycle in range(12):
        length = problem.config.get("ripple_length", 183)
        trace = make_sweep(problem, model, base, length, 1.7, slow)
        lists = candidates(model, trace, 0.8)
        refine_batch(problem, model, trace, lists, cut=0.956, twice=cycle < 2)
        sub = AffineSearch(
            problem, groups, model.rows, model.rhs, base, np.sqrt(problem.axis**2 + 0.01)
        )
        base = np.clip(sub.minimize(70 if cycle % 2 == 0 else 110), -3.1, 3.1)
        slow = initial if cycle % 3 == 1 else None
        if problem.budget - problem.calls < length + 245 or sum(map(len, model.rows)) > 0.88 * len(
            base
        ):
            break
    return base
