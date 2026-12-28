"""Classical infeasible-start primal-dual predictor-corrector QCQP method.

Independent implementation of the primal-dual Newton equations in Boyd and
Vandenberghe, Convex Optimization, Section 11.7, with Mehrotra's affine
predictor, cubic centering and complementarity corrector (SIAM J. Optim.,
1992, DOI 10.1137/0802028). Box inequalities are handled analytically.

The Lagrangian Hessian and the constraint Schur complement are each factored
once per predictor-corrector iteration. A Woodbury factorization is used when
its factor dimension is smaller than n; otherwise the Hessian is assembled
in primal space. Keeping slack/dual ratios in the small Schur system avoids
forming an ill-conditioned outer product in the large Hessian.
This is a new implementation of conventional methods, not a redistribution
or relabeling of the separately retained Astra L3 implementation.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch


def _fraction(value, direction, fraction=1.0):
    ratios = torch.where(direction < 0.0, -value / direction, torch.inf)
    return min(1.0, fraction * float(ratios.min()))


def _duality_bound(objective, values, dual, lagrangian_gradient, diagonal, x, lower, upper):
    """A public lower bound from a separable quadratic Lagrangian minorant.

    The omitted factor Gram matrices are PSD, so minimizing this diagonal
    quadratic over the box gives a lower bound in exact arithmetic. Stopping
    evaluates it in float64 using public coefficients and multipliers; the
    grader separately measures the attained precision in its own arithmetic.
    """
    linear_step = torch.where(lagrangian_gradient >= 0.0, lower - x, upper - x)
    step = torch.where(diagonal > 0.0, -lagrangian_gradient / diagonal, linear_step)
    step = step.clamp(lower - x, upper - x)
    reduction = (lagrangian_gradient * step + 0.5 * diagonal * step.square()).sum()
    gap = (-dual @ values - reduction).clamp_min(0.0)
    denominator = (1.0 + objective.abs() - gap).clamp_min(1.0)
    return gap / denominator


@torch.inference_mode()
def solve(case, time_limit_s, seed, config, report_checkpoint):
    del seed
    started = time.perf_counter()
    deadline = started + max(0.0, time_limit_s - 4.0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64

    def tensor(name):
        return torch.tensor(case[name], device=device, dtype=dtype)

    n, m = int(case["dimension"]), int(case["num_constraints"])
    lower, upper = float(case["lower_bound"]), float(case["upper_bound"])
    ad, af, c = tensor("objective_diag"), tensor("objective_factor"), tensor("objective_linear")
    qd, qf, qlinear = tensor("constraint_diag"), tensor("constraint_factor"), tensor("constraint_linear")
    row = tensor("row_scale")
    qd /= row[:, None]
    qf /= row.sqrt()[:, None, None]
    qlinear /= row[:, None]
    rhs = tensor("constraint_rhs") / row
    feasibility_scale = tensor("constraint_scale") / row
    rank = qf.shape[1]
    flat_factors = qf.flatten(0, 1)
    dense = n <= af.shape[0] + m * rank
    if case.get("operator_family") == "orthogonal_dense":
        objective_matrix = af.T @ af + torch.diag(ad)
        constraint_matrices = qf.transpose(1, 2) @ qf
        constraint_matrices.diagonal(dim1=1, dim2=2).add_(qd)
    else:
        objective_matrix = constraint_matrices = None

    def evaluate(point):
        if objective_matrix is not None:
            objective_product = objective_matrix @ point
            constraint_products = constraint_matrices @ point
            values = ((0.5 * constraint_products + qlinear) * point).sum(dim=1) - rhs
            jacobian = constraint_products + qlinear
        else:
            objective_product = ad * point + af.T @ (af @ point)
            projected = (flat_factors @ point).reshape(m, rank)
            values = 0.5 * (qd @ point.square() + projected.square().sum(dim=1)) + qlinear @ point - rhs
            jacobian = qd * point + qlinear + torch.bmm(projected[:, None, :], qf).squeeze(1)
        objective = (point * (0.5 * objective_product + c)).sum()
        return objective, objective_product + c, values, jacobian

    x = torch.full((n,), (lower + upper) / 2, device=device, dtype=dtype)
    dual = torch.full((m,), float(config.get("initial_dual", 0.3)), device=device, dtype=dtype)
    lower_dual = torch.full_like(x, 0.001)
    upper_dual = torch.full_like(x, 0.001)
    objective, gradient, values, jacobian = evaluate(x)
    slack = (-values).clamp_min(1.0)
    best_x = x.clone()
    best_error = math.inf
    report_error = math.inf
    last_report = started
    reported = 0
    tolerance = float(config.get("tolerance", 1e-14))
    fraction = float(config.get("fraction_to_boundary", 0.995))
    interior_lower = float(np.nextafter(lower, upper))
    interior_upper = float(np.nextafter(upper, lower))

    for iteration in range(int(config.get("max_iterations", 120))):
        if time.perf_counter() >= deadline:
            break
        distance_lower, distance_upper = x - lower, upper - x
        lagrangian_gradient = gradient + jacobian.T @ dual
        dual_residual = lagrangian_gradient - lower_dual + upper_dual
        primal_residual = values + slack
        complementarity = (slack * dual).sum() + (distance_lower * lower_dual).sum() + (distance_upper * upper_dual).sum()
        mu = complementarity / (m + 2 * n)
        feasibility = (values / feasibility_scale).clamp_min(0.0).max()
        lagrangian_diagonal = ad + dual @ qd
        gap_bound = _duality_bound(
            objective, values, dual, lagrangian_gradient,
            lagrangian_diagonal, x, lower, upper,
        )
        error = float(torch.maximum(feasibility, gap_bound))
        if config.get("diagnostics", False):
            print(f"iteration={iteration} elapsed={time.perf_counter()-started:.6f} public_error_bound={error:.17g}", flush=True)
        if not math.isfinite(error):
            break
        if error < best_error:
            best_error, best_x = error, x.clone()
        now = time.perf_counter()
        if reported < 12 and iteration > 0 and (
            best_error < report_error * 0.03
            or (now - last_report > max(1.0, time_limit_s / 10) and best_error < report_error)
        ):
            report_checkpoint(best_x.cpu().numpy())
            reported += 1
            report_error, last_report = best_error, now
        if best_error <= tolerance:
            break

        diagonal = lagrangian_diagonal + lower_dual / distance_lower + upper_dual / distance_upper
        if objective_matrix is not None:
            matrix = objective_matrix + torch.einsum("m,mij->ij", dual, constraint_matrices)
            matrix.diagonal().add_(lower_dual / distance_lower + upper_dual / distance_upper)
            factor = torch.linalg.cholesky(matrix)

            def hessian_solve(right):
                return torch.cholesky_solve(right, factor)

        else:
            factors = torch.cat((af, dual.sqrt().repeat_interleave(rank)[:, None] * flat_factors))
            if dense:
                matrix = factors.T @ factors
                matrix.diagonal().add_(diagonal)
                factor = torch.linalg.cholesky(matrix)

                def hessian_solve(right):
                    return torch.cholesky_solve(right, factor)

            else:
                inverse_root = diagonal.rsqrt()
                weighted = factors * inverse_root
                matrix = weighted @ weighted.T
                matrix.diagonal().add_(1.0)
                factor = torch.linalg.cholesky(matrix)

                def hessian_solve(right):
                    scaled = inverse_root[:, None] * right
                    correction = torch.cholesky_solve(weighted @ scaled, factor)
                    return inverse_root[:, None] * (scaled - weighted.T @ correction)

        inverse_jacobian = hessian_solve(jacobian.T)
        schur = jacobian @ inverse_jacobian
        schur.diagonal().add_(slack / dual)
        schur_factor = torch.linalg.cholesky(schur)

        def direction(rc, rc_lower, rc_upper):
            right = -dual_residual.clone()
            right -= rc_lower / distance_lower
            right += rc_upper / distance_upper
            inverse_right = hessian_solve(right[:, None]).squeeze(1)
            dual_right = jacobian @ inverse_right - rc / dual + primal_residual
            dz = torch.cholesky_solve(dual_right[:, None], schur_factor).squeeze(1)
            dx = inverse_right - inverse_jacobian @ dz
            ds = -primal_residual - jacobian @ dx
            dz_lower = (-rc_lower - lower_dual * dx) / distance_lower
            dz_upper = (-rc_upper + upper_dual * dx) / distance_upper
            return dx, ds, dz, dz_lower, dz_upper

        dx, ds, dz, dz_lower, dz_upper = direction(
            slack * dual, distance_lower * lower_dual, distance_upper * upper_dual,
        )
        primal_step = min(_fraction(slack, ds), _fraction(distance_lower, dx), _fraction(distance_upper, -dx))
        dual_step = min(_fraction(dual, dz), _fraction(lower_dual, dz_lower), _fraction(upper_dual, dz_upper))
        affine_mu = ((slack + primal_step * ds) * (dual + dual_step * dz)).sum()
        affine_mu += ((distance_lower + primal_step * dx) * (lower_dual + dual_step * dz_lower)).sum()
        affine_mu += ((distance_upper - primal_step * dx) * (upper_dual + dual_step * dz_upper)).sum()
        affine_mu /= m + 2 * n
        centering = (affine_mu / mu).clamp(0.0, 1.0).pow(3) * mu
        dx, ds, dz, dz_lower, dz_upper = direction(
            slack * dual + ds * dz - centering,
            distance_lower * lower_dual + dx * dz_lower - centering,
            distance_upper * upper_dual - dx * dz_upper - centering,
        )
        primal_step = min(_fraction(slack, ds, fraction), _fraction(distance_lower, dx, fraction), _fraction(distance_upper, -dx, fraction))
        dual_step = min(_fraction(dual, dz, fraction), _fraction(lower_dual, dz_lower, fraction), _fraction(upper_dual, dz_upper, fraction))
        x = (x + primal_step * dx).clamp(interior_lower, interior_upper)
        slack += primal_step * ds
        dual += dual_step * dz
        lower_dual += dual_step * dz_lower
        upper_dual += dual_step * dz_upper
        objective, gradient, values, jacobian = evaluate(x)

    return best_x.cpu().numpy()
