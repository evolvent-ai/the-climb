"""Primal-dual predictor-corrector steps with implicit quadratic operators."""

from __future__ import annotations

import math

import torch


class Quadratics:
    """Objective and row-normalized constraint operators."""

    def __init__(self, case, check_time):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.check_time = check_time

        def tensor(key):
            return torch.as_tensor(case[key], device=self.device, dtype=torch.float64)

        self.n = int(case["dimension"])
        self.m = int(case["num_constraints"])
        self.rank = int(case["rank"])
        self.lower = float(case["lower_bound"])
        self.upper = float(case["upper_bound"])
        self.diag = tensor("objective_diag")
        self.factor = tensor("objective_factor")
        self.linear = tensor("objective_linear")
        scale = tensor("row_scale")
        self.error_scale = tensor("constraint_scale") / scale
        self.rhs = tensor("constraint_rhs") / scale
        self.row_linear = tensor("constraint_linear") / scale[:, None]
        self.row_diag = tensor("constraint_diag") / scale[:, None]
        check_time()
        factors = tensor("constraint_factor")
        # On CPU, as_tensor may share the caller's arrays.
        if self.device.type == "cpu":
            factors = factors.clone()
        self.factors = factors.div_(scale.sqrt()[:, None, None]).contiguous()
        self.flat = self.factors.view(-1, self.n)
        self.factor_diagonals = torch.linalg.vector_norm(self.factors, dim=1).square()
        # Compare actual diagonal and factor curvature after removing row
        # scaling. Switch to a direct solve earlier if the diagonal term
        # would be lost at the precision of the inner factor products.
        self.weak_curvature = bool(
            self.row_diag.mean() < torch.finfo(torch.float32).eps * self.factor_diagonals.mean()
        )
        check_time()
        self.single_factors = self.flat.float()

    def evaluate(self, x):
        projected = self.factor @ x
        value = (0.5 * self.diag * x + self.linear) @ x + 0.5 * (projected @ projected)
        gradient = self.diag * x + self.factor.T @ projected + self.linear
        projected_rows = (self.flat @ x).view(self.m, self.rank)
        values = (
            0.5 * (self.row_diag @ x.square())
            + 0.5 * projected_rows.square().sum(1)
            + self.row_linear @ x
            - self.rhs
        )
        rows = (self.factors.transpose(1, 2) @ projected_rows.unsqueeze(2)).squeeze(2)
        rows.add_(self.row_diag * x).add_(self.row_linear)
        return value, gradient, values, rows

    def diagnostics(self, x, value, g, z, lag_gradient, lag_diagonal):
        """Minimize the separable Lagrangian minorant over the box."""
        # The omitted factor terms in the quadratic Taylor expansion are PSD.
        step = torch.clamp(
            -lag_gradient / lag_diagonal.clamp_min(1e-100), self.lower - x, self.upper - x
        )
        lower = value + z @ g + (lag_gradient + 0.5 * lag_diagonal * step) @ step
        return torch.stack((value, lower, (g / self.error_scale).amax())).tolist()

    def second_order_terms(self, dx, dz):
        """Nonlinear primal and stationarity residuals of an affine step."""
        projected = (self.flat @ dx).view(self.m, self.rank)
        curvature = self.row_diag @ dx.square() + projected.square().sum(1)
        cross = (dz @ self.row_diag) * dx + self.flat.T @ (dz[:, None] * projected).flatten()
        return 0.5 * curvature, cross

    def direct_system(self, z, rows, diagonal, slack_ratio, weight_tolerance):
        # Constraint factors with vanishing multipliers have negligible Hessians.
        # Their Jacobian rows still participate in the Newton equations.
        active = (z > weight_tolerance * z.max()).nonzero().flatten()
        k = (1 + len(active)) * self.rank
        scale = diagonal.rsqrt()
        basis = torch.empty((k + self.m, self.n), dtype=z.dtype, device=z.device)
        torch.mul(self.factor, scale, out=basis[:self.rank])
        selected = basis[self.rank:k].view(len(active), self.rank, self.n)
        if len(active) == self.m:
            selected.copy_(self.factors)
        else:
            torch.index_select(self.factors, 0, active, out=selected)
        selected.mul_(scale).mul_(z[active].sqrt()[:, None, None])
        torch.mul(rows, scale, out=basis[k:])
        self.check_time()
        apply = saddle_preconditioner(basis, k, slack_ratio, self.check_time)

        def solve(rhs_x, rhs_g):
            scaled_rhs = scale * rhs_x
            dx, dz = apply(scaled_rhs, rhs_g)
            if self.weak_curvature:
                # Subtraction in the Woodbury formula can lose precision
                # along directions with very little diagonal curvature.
                # Refine the scaled system once with the existing Cholesky.
                self.check_time()
                products = basis @ dx
                residual_g = rhs_g - products[k:] + slack_ratio * dz
                products[k:] = dz
                residual_x = scaled_rhs - dx - basis.T @ products
                refine_x, refine_z = apply(residual_x, residual_g)
                dx = dx + refine_x
                dz = dz + refine_z
            return scale * dx, dz

        return solve

    def iterative_system(self, z, rows, diagonal, slack_ratio, cg_steps, cg_tol):
        # Curvature of the weighted mean factor is kept exactly. The diagonal
        # of the remaining factor covariance preconditions the Krylov solve.
        weight = z.sum()
        common = ((z / weight.sqrt()) @ self.factors.view(self.m, -1)).view(self.rank, self.n)
        covariance_diag = (z @ self.factor_diagonals - common.square().sum(0)).clamp_min_(0.0)
        scale = (diagonal + covariance_diag).rsqrt()
        common.mul_(scale)
        basis = torch.cat((self.factor * scale, common, rows * scale))
        apply = saddle_preconditioner(basis, 2 * self.rank, slack_ratio, self.check_time)
        single_weight = z.float()
        diagonal_difference = covariance_diag * scale.square()

        def correction(v):
            # Only the approximate linear-system products use single precision.
            arg = (scale * v).float()
            product = (self.single_factors @ arg).view(self.m, self.rank)
            weighted = self.single_factors.T @ (single_weight[:, None] * product).flatten()
            return scale * weighted - diagonal_difference * v - common.T @ (common @ v)

        def solve(rhs_x, rhs_g):
            dx, dz = apply(scale * rhs_x, rhs_g)
            residual = -correction(dx)
            search, dual_search = apply(residual)
            image = residual
            rho = (residual @ search).clamp_min(0.0)
            threshold = cg_tol**2 * rho + 1e-100
            for _ in range(cg_steps):
                self.check_time()
                # image is the preconditioning matrix times the search vector.
                # Including the dual equation in apply avoids large 1/slack terms.
                product = image + correction(search)
                denominator = search @ product
                alpha = torch.where(denominator > 0.0, rho / denominator, 0.0)
                dx = dx + alpha * search
                dz = dz + alpha * dual_search
                residual = residual - alpha * product
                preconditioned, multiplier = apply(residual)
                next_rho = (residual @ preconditioned).clamp_min(0.0)
                if (next_rho <= threshold) | (denominator <= 0.0):
                    break
                beta = next_rho / rho.clamp_min(1e-200)
                search = preconditioned + beta * search
                dual_search = multiplier + beta * dual_search
                image = residual + beta * image
                rho = next_rho
            return scale * dx, dz

        return solve


def equilibrated_cholesky(matrix):
    scale = matrix.diagonal().clamp_min(1e-300).rsqrt()
    matrix.mul_(scale[:, None]).mul_(scale)
    try:
        chol = torch.linalg.cholesky(matrix)
    except torch.linalg.LinAlgError:
        # Nearly dependent rows may lose definiteness to roundoff after
        # elimination. The scaled diagonal is one before this small shift.
        matrix.diagonal().add_(64 * torch.finfo(matrix.dtype).eps)
        chol = torch.linalg.cholesky(matrix)
    return scale, chol


def scaled_solve(chol, scale, rhs):
    return scale * torch.cholesky_solve((scale * rhs)[:, None], chol).flatten()


def saddle_preconditioner(basis, factor_rows, slack_ratio, check_time):
    """Solve a scaled saddle system by eliminating the primal variables.

    For F and J stacked vertically, the system is
        (I + F.T F) dx + J.T dz = v,
                     J dx - S dz = rhs_g.
    Here S = diag(slack_ratio). Its inverse never has to be formed.
    """
    gram = basis @ basis.T
    gram.diagonal()[:factor_rows].add_(1.0)
    gram.diagonal()[factor_rows:].add_(slack_ratio)
    check_time()
    scale, chol = equilibrated_cholesky(gram)

    def apply(v, rhs_g=None):
        rhs = basis @ v
        if rhs_g is not None:
            rhs[factor_rows:] -= rhs_g
        solution = scaled_solve(chol, scale, rhs)
        return v - basis.T @ solution, solution[factor_rows:]

    return apply


def positive_steps(direction, slacks, duals, fraction):
    dx, dz, ds, dz_lower, dz_upper = direction
    slack, lower_slack, upper_slack = slacks
    z, lower_dual, upper_dual = duals
    primal_rate = torch.stack(
        ((-ds / slack).amax(), (-dx / lower_slack).amax(), (dx / upper_slack).amax())
    ).amax()
    dual_rate = torch.stack(
        ((-dz / z).amax(), (-dz_lower / lower_dual).amax(), (-dz_upper / upper_dual).amax())
    ).amax()
    rates = torch.stack((primal_rate, dual_rate)).clamp_min(1e-30)
    return (fraction / rates).clamp_max(1.0).tolist()


def optimize(model, progress, config):
    """Mehrotra predictor-corrector steps with nonlinear residual correction."""
    x = torch.zeros_like(model.linear)
    z = torch.full_like(model.rhs, 0.35)
    lower_dual = torch.full_like(x, 0.05)
    upper_dual = lower_dual.clone()
    slack = model.rhs.clamp_min(1.0)
    max_iterations = int(config.get("max_iterations", 64))
    cg_steps = int(config.get("cg_iterations", 12))
    cg_tol = float(config.get("cg_tolerance", 0.003))
    direct_after = 6 if model.weak_curvature else 30
    if model.weak_curvature:
        cg_steps = min(cg_steps, 10)
        cg_tol = max(cg_tol, 0.01)
    lower_interior = math.nextafter(model.lower, model.upper)
    upper_interior = math.nextafter(model.upper, model.lower)
    for iteration in range(max_iterations + 1):
        model.check_time()
        value, grad, g, rows = model.evaluate(x)
        lag_gradient = grad + rows.T @ z
        lag_diagonal = model.diag + z @ model.row_diag
        diagnostics = model.diagnostics(x, value, g, z, lag_gradient, lag_diagonal)
        error = progress.observe(x, *diagnostics)
        if iteration == max_iterations or error <= 3e-15 or not math.isfinite(error):
            return
        model.check_time()
        lower_slack = (x - model.lower).clamp_min(1e-30)
        upper_slack = (model.upper - x).clamp_min(1e-30)
        bound_curvature = lower_dual / lower_slack + upper_dual / upper_slack
        slack_ratio = slack / z
        diagonal = lag_diagonal + bound_curvature
        if iteration >= direct_after:
            linear_solve = model.direct_system(z, rows, diagonal, slack_ratio, 1e-6)
        else:
            linear_solve = model.iterative_system(z, rows, diagonal, slack_ratio, cg_steps, cg_tol)

        primal_residual = g + slack
        dual_residual = lag_gradient - lower_dual + upper_dual

        def direction(rc, rc_lower, rc_upper, curvature=0.0, cross=0.0):
            model.check_time()
            rhs_x = -dual_residual - rc_lower / lower_slack + rc_upper / upper_slack - cross
            rhs_g = rc / z - primal_residual - curvature
            dx, dz = linear_solve(rhs_x, rhs_g)
            ds = -primal_residual - rows @ dx - curvature
            dz_lower = (-rc_lower - lower_dual * dx) / lower_slack
            dz_upper = (-rc_upper + upper_dual * dx) / upper_slack
            return dx, dz, ds, dz_lower, dz_upper

        slacks = (slack, lower_slack, upper_slack)
        duals = (z, lower_dual, upper_dual)
        rc, rc_lower, rc_upper = (s * d for s, d in zip(slacks, duals))
        affine = direction(rc, rc_lower, rc_upper)
        a, b = positive_steps(affine, slacks, duals, 1.0)
        dx, dz, ds, dz_lower, dz_upper = affine
        complementarity = rc.sum() + rc_lower.sum() + rc_upper.sum()
        predicted = (
            (slack + a * ds) @ (z + b * dz)
            + (lower_slack + a * dx) @ (lower_dual + b * dz_lower)
            + (upper_slack - a * dx) @ (upper_dual + b * dz_upper)
        )
        centering = (predicted / complementarity).clamp(0.0, 1.0).pow(3)
        target = centering * complementarity / (model.m + 2 * model.n)
        model.check_time()
        curvature, cross = model.second_order_terms(dx, dz)
        corrected = direction(
            rc + ds * dz - target,
            rc_lower + dx * dz_lower - target,
            rc_upper - dx * dz_upper - target,
            curvature,
            cross,
        )
        del linear_solve
        a, b = positive_steps(corrected, slacks, duals, 0.995)
        dx, dz, ds, dz_lower, dz_upper = corrected
        x = (x + a * dx).clamp(lower_interior, upper_interior)
        slack = (slack + a * ds).clamp_min(1e-24)
        z = (z + b * dz).clamp_min(1e-24)
        lower_dual = (lower_dual + b * dz_lower).clamp_min(1e-30)
        upper_dual = (upper_dual + b * dz_upper).clamp_min(1e-30)


def solve_structured(case, config, progress, check_time):
    with torch.inference_mode():
        try:
            model = Quadratics(case, check_time)
            optimize(model, progress, config)
        except (torch.linalg.LinAlgError, torch.OutOfMemoryError):
            # The latest accepted point is already held in host memory.
            return
