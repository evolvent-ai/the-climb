"""Nonmonotone APDB-yx and fixed last-iterate restarts, implemented from TeX.

Aybat and Wang, arXiv:2605.29291v1, Section 2.2 and Section 5.1.
This implements the Euclidean, mu=0 updates and the exact quadratic
backtracking test. eta=.7, c_alpha=.4, delta=.5 follow the paper. The optional
fixed restart uses the last iterate, as the numerical experiments specify.
The adaptive smoothed-gap restart is a different method and is not claimed.

Task adaptations: positive public row scaling, dimension-based dual/primal
step ratio, public KKT incumbent selection and a public duality-gap stopping
check, bounded checkpoints. The gap bound is exact in real arithmetic and is
evaluated in float64; attained precision is measured independently by the grader.
No source from the authors' unlicensed repository is included.
"""

from __future__ import annotations

import math
import time

import torch


@torch.inference_mode()
def solve(case, time_limit_s, seed, config, report_checkpoint):
    del seed
    started = time.perf_counter()
    deadline = started + max(0.0, time_limit_s - 4.0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def tensor(name):
        return torch.tensor(case[name], dtype=torch.float64, device=device)

    n, m = int(case["dimension"]), int(case["num_constraints"])
    lower, upper = float(case["lower_bound"]), float(case["upper_bound"])
    ad, af, linear = tensor("objective_diag"), tensor("objective_factor"), tensor("objective_linear")
    qd, qf, qlinear = tensor("constraint_diag"), tensor("constraint_factor"), tensor("constraint_linear")
    normalization = str(config.get("row_normalization", "row_scale"))
    if normalization not in {"row_scale", "constraint_scale"}:
        raise ValueError("unknown positive row normalization")
    scale = tensor(normalization)
    qd /= scale[:, None]
    qf /= torch.sqrt(scale)[:, None, None]
    qlinear /= scale[:, None]
    rhs = tensor("constraint_rhs") / scale
    scoring_scale = tensor("constraint_scale") / scale
    flat_factors = qf.flatten(0, 1)

    gamma = float(config.get("gamma", m / n * float(config.get("gamma_multiplier", 1.0))))
    initial_tau = float(config.get("initial_tau", 1.0))
    restart_every = int(config.get("restart_every", 0))
    check_every = int(config.get("check_every", 20))
    gap_tolerance = float(config.get("gap_tolerance", 1e-14))
    if not (math.isfinite(gamma) and gamma > 0 and math.isfinite(initial_tau) and initial_tau > 0):
        raise ValueError("step sizes must be finite and positive")
    if restart_every < 0 or check_every < 1:
        raise ValueError("invalid restart or checking period")

    def constraints(point):
        projected = (flat_factors @ point).reshape(m, -1)
        values = 0.5 * (qd @ point.square() + projected.square().sum(dim=1))
        return values + qlinear @ point - rhs, projected

    def gradient(point, dual, projected):
        result = ad * point + af.T @ (af @ point) + linear
        result += (dual @ qd) * point + dual @ qlinear
        result += flat_factors.T @ (dual[:, None] * projected).flatten()
        return result

    def measures(point, dual, values, projected) -> tuple[float, float]:
        """Return the KKT incumbent ranking and public feasibility/gap estimate."""
        grad = gradient(point, dual, projected)
        mapping = point - (point - grad).clamp(lower, upper)
        stationarity = mapping.abs().max() / linear.abs().max().clamp_min(1.0)
        feasibility = (values.clamp_min(0.0) / scoring_scale).max()
        complementarity = (dual * values).abs().max() / dual.abs().max().clamp_min(1.0)
        kkt = torch.stack((stationarity, feasibility, complementarity)).max()
        # Discarding PSD factor curvature gives a separable Lagrangian
        # minorant. Its box minimum bounds the remaining objective gap.
        diagonal = ad + dual @ qd
        endpoint = torch.where(grad >= 0.0, lower - point, upper - point)
        step = torch.where(diagonal > 0.0, -grad / diagonal, endpoint)
        step = step.clamp(lower - point, upper - point)
        reduction = (grad * step + 0.5 * diagonal * step.square()).sum()
        gap = (-dual @ values - reduction).clamp_min(0.0)
        objective = 0.5 * ((ad * point.square()).sum() + (af @ point).square().sum()) + linear @ point
        gap /= (1.0 + objective.abs() - gap).clamp_min(1.0)
        return float(kkt), float(torch.maximum(feasibility, gap))

    x = torch.zeros(n, dtype=torch.float64, device=device)
    dual = torch.zeros(m, dtype=torch.float64, device=device)
    best_x = x.clone()
    best_residual = math.inf
    reported_residual = math.inf
    last_report = started
    reported = 0
    tau = previous_tau = initial_tau
    previous_sigma = gamma * tau
    previous_alpha = 0.4 / previous_sigma
    values, projected = constraints(x)
    previous_values = values.clone()

    for iteration in range(int(config.get("max_iterations", 50000))):
        accepted = False
        for _ in range(100):
            if time.perf_counter() >= deadline:
                break
            sigma = gamma * tau
            theta = previous_sigma / sigma
            alpha = 0.4 / sigma
            dual_next = (dual + sigma * ((1.0 + theta) * values - theta * previous_values)).clamp_min(0.0)
            x_next = (x - tau * gradient(x, dual_next, projected)).clamp(lower, upper)
            values_next, projected_next = constraints(x_next)
            dx, dy = x_next - x, dual_next - dual
            dx2, dy2 = dx.square().sum(), dy.square().sum()
            af_dx = af @ dx
            qf_dx = projected_next - projected
            bregman = 0.5 * ((ad * dx.square()).sum() + af_dx.square().sum())
            bregman += 0.5 * (dual_next * (qd @ dx.square() + qf_dx.square().sum(dim=1))).sum()
            test = bregman + (values_next - values).square().sum() / (2.0 * alpha)
            test -= 0.5 * dx2 / tau + 0.5 * (1.0 / sigma - theta * previous_alpha) * dy2
            # One host synchronization per line-search decision, including the
            # finite check; the paper's acceptance inequality is unchanged.
            margin = float(test + 0.25 * (dx2 / tau + dy2 / sigma))
            if math.isfinite(margin) and margin <= 0.0:
                accepted = True
                break
            tau *= 0.7
        if not accepted:
            break
        x, dual = x_next, dual_next
        previous_values, values, projected = values, values_next, projected_next
        previous_sigma, previous_alpha = sigma, alpha
        accepted_tau = tau
        tau = accepted_tau * math.sqrt(1.0 + accepted_tau / previous_tau)
        previous_tau = accepted_tau

        if (iteration + 1) % check_every == 0 or iteration == 0:
            current, error_bound = measures(x, dual, values, projected)
            if current < best_residual:
                best_residual, best_x = current, x.clone()
            now = time.perf_counter()
            if reported < 12 and (
                best_residual < reported_residual * 0.1
                or (now - last_report > max(1.0, time_limit_s / 10) and best_residual < reported_residual)
            ):
                report_checkpoint(best_x.cpu().numpy())
                reported += 1
                reported_residual, last_report = best_residual, now
            if error_bound <= gap_tolerance:
                # Return the point tested with its own dual even if an
                # earlier point had a smaller KKT residual.
                if config.get("diagnostics", False):
                    print(f"iteration={iteration + 1} kkt_residual={current:.17g} public_error_bound={error_bound:.17g}", flush=True)
                return x.cpu().numpy()
            if now >= deadline:
                break
        if restart_every and (iteration + 1) % restart_every == 0:
            previous_values = values.clone()
            tau = previous_tau = initial_tau
            previous_sigma = gamma * tau
            previous_alpha = 0.4 / previous_sigma

    current, _ = measures(x, dual, values, projected)
    if current < best_residual:
        best_x = x
    return best_x.cpu().numpy()
