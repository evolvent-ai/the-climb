"""Bounded first-order optimization using the public transformed families.

The objective offset is unknown. Gradient differences reveal the rotation
blocks, polynomial interactions or one-sided warp curvature. Every inferred
point competes on the same oracle as the local quasi-Newton steps.
"""

from __future__ import annotations

import numpy as np
from l3.search import BudgetStop, Search, descent, hessian_scale, initial_scale


def _linear_model(problem, family):
    """Recover independent blocks first, then fit the cross-block couplings."""
    n = len(problem.origin)
    if n < 1200:
        from l3.partition_small import identify

        groups = identify(problem, family)
    else:
        from l3.partitioning import fast

        groups = fast(problem, family)

    if not groups or not np.array_equal(np.sort(np.concatenate(groups)), np.arange(n)):
        raise ValueError("incomplete block partition")

    if family == "levy":
        from l3.levy_linear import solve

        return solve(problem, groups), groups

    from l3.block_check import repair
    from l3.demix import graph_edges, solve_quartic, solve_rosen

    groups = repair(problem, groups)
    if family == "quartic":
        from l3.edge_axes import build

        if n < 5000:
            problem.config.update(problem.config.get("compact_edge_options", {}))
        transform, successor, coupling = build(problem, groups)
        point = solve_quartic(problem, transform, successor, coupling)
    else:
        from l3.moments import compressed

        transform = compressed(problem, groups, family)
        successor, coupling = graph_edges(problem, transform, family)
        point = solve_rosen(problem, transform, successor, coupling)
    return point, groups


def _warped_model(problem):
    """Start from a bounded descent, then fit the warp from gradient traces."""
    from l3.solver import polynomial_warp, seed_field

    warm = problem.config.get("warm_steps", 14)
    if warm:
        _polish(problem, problem.origin, warm)
    field, _ = seed_field(problem)
    if field is not None:
        return polynomial_warp(problem, field)

    from l3.levy_model import solve

    return solve(problem)


def _polish(problem, point, steps):
    point = np.clip(point, problem.lower, problem.upper)
    diagonal = hessian_scale(problem, point, problem.axis)
    descent(problem, point, diagonal, steps)


def _run(problem):
    n = len(problem.origin)
    problem.initial_value, problem.initial_grad = problem.value_grad(problem.origin)
    # The structured probes use the public box and variable 24/32/40/48 blocks.
    # With small budgets or other domains spend the calls on a local solve.
    if (
        n < 640
        or n % 8
        or problem.budget < 350
        or not np.all(problem.lower == -5.0)
        or not np.all(problem.upper == 5.0)
    ):
        problem.axis = initial_scale(problem, min(7, max(1, problem.budget // 8)))
        diagonal = hessian_scale(
            problem, problem.origin, problem.axis, min(8, max(1, problem.budget // 10))
        )
        descent(problem, problem.origin, diagonal, problem.budget)
        return

    from l3.structured import classify

    family = classify(problem)
    problem.axis = initial_scale(problem)
    if family == "warp":
        point = _warped_model(problem)
    else:
        point, groups = _linear_model(problem, family)

    if not problem.settled:
        _polish(problem, point, 3000)

    if family in ("rosen", "quartic") and n <= 2560 and problem.budget - problem.calls >= 1050:
        from l3.poly_retry import rescue

        rescue(problem, family, groups)


def optimize(oracle, bounds, budget: int, seed: int, config: dict) -> np.ndarray:
    """Return the best feasible vector already evaluated in this call."""
    problem = Search(oracle, bounds, budget, seed, config)
    try:
        _run(problem)
    except BudgetStop:
        pass
    except (np.linalg.LinAlgError, ValueError, IndexError, ArithmeticError):
        # Degenerate fits can leave a rank-deficient or empty subproblem.
        # Use the remaining evaluations on the full objective from the incumbent.
        if problem.calls and problem.calls < problem.budget:
            try:
                _polish(problem, problem.best_x, problem.budget - problem.calls)
            except (BudgetStop, np.linalg.LinAlgError, FloatingPointError):
                pass
    return problem.best_x
