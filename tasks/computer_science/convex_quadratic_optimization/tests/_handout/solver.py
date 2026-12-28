"""Editable starter: normalized matrix-free projected primal-dual descent."""
from __future__ import annotations

import time

import numpy as np
import torch

from problem import MAX_REPORTED_CHECKPOINTS


def solve(
    case: dict,
    time_limit_s: float,
    seed: int,
    config: dict,
    report_checkpoint,
) -> np.ndarray:
    del seed
    started = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64

    def tensor(name: str) -> torch.Tensor:
        return torch.as_tensor(case[name], dtype=dtype, device=device)

    ad, af, linear = tensor("objective_diag"), tensor("objective_factor"), tensor("objective_linear")
    qd, qf, qlinear = tensor("constraint_diag"), tensor("constraint_factor"), tensor("constraint_linear")
    rhs, scale = tensor("constraint_rhs"), tensor("constraint_scale")
    qd = qd / scale[:, None]
    qf = qf / torch.sqrt(scale)[:, None, None]
    qlinear = qlinear / scale[:, None]
    rhs = rhs / scale

    n, m = int(case["dimension"]), int(case["num_constraints"])
    lower, upper = float(case["lower_bound"]), float(case["upper_bound"])
    x = torch.zeros(n, dtype=dtype, device=device)
    dual = torch.zeros(m, dtype=dtype, device=device)
    velocity = torch.zeros_like(x)
    best_x = x.clone()
    best_objective = float("inf")
    best_violation = float("inf")
    primal_step = float(config.get("primal_step", 0.10))
    dual_step = float(config.get("dual_step", 0.05))
    momentum = float(config.get("momentum", 0.0))
    max_iterations = max(1, int(config.get("max_iterations", 1_000_000_000)))
    time_margin = max(0.0, float(config.get("time_margin_sec", 2.0)))
    active_horizon = max(time_limit_s - time_margin, 0.1)
    checkpoint_interval = active_horizon / MAX_REPORTED_CHECKPOINTS
    next_checkpoint = checkpoint_interval
    reported = 0

    def objective(point: torch.Tensor):
        projected = af @ point
        value = 0.5 * torch.dot(ad * point, point)
        value = value + 0.5 * torch.dot(projected, projected) + torch.dot(linear, point)
        gradient = ad * point + af.T @ projected + linear
        return value, gradient

    def constraints(point: torch.Tensor):
        projected = torch.einsum("mrn,n->mr", qf, point)
        values = 0.5 * (qd @ (point * point))
        values = values + 0.5 * torch.sum(projected * projected, dim=1)
        return values + qlinear @ point - rhs, projected

    with torch.inference_mode():
        for iteration in range(max_iterations):
            objective_value, gradient = objective(x)
            values, projected = constraints(x)
            violation = float(torch.max(torch.clamp(values, min=0.0)).item())
            objective_float = float(objective_value.item())
            if (violation <= 1e-7 and objective_float < best_objective) or (
                best_violation > 1e-7 and violation < best_violation
            ):
                best_x = x.clone()
                best_objective = objective_float
                best_violation = violation

            lagrangian = gradient + (dual @ qd) * x + dual @ qlinear
            lagrangian += torch.einsum("m,mrn,mr->n", dual, qf, projected)
            rms = torch.linalg.vector_norm(lagrangian) / np.sqrt(n)
            direction = lagrangian / torch.clamp(rms, min=1.0)
            velocity.mul_(momentum).add_(direction)
            candidate = torch.clamp(x - primal_step * velocity, lower, upper)
            extrapolated = torch.clamp(2.0 * candidate - x, lower, upper)
            extrapolated_values, _ = constraints(extrapolated)
            dual = torch.clamp(dual + dual_step * extrapolated_values, min=0.0)
            x = candidate

            if (iteration + 1) % 10 == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - started
                if (
                    reported < MAX_REPORTED_CHECKPOINTS
                    and elapsed >= next_checkpoint
                ):
                    report_checkpoint(best_x.detach().cpu().numpy())
                    reported += 1
                    next_checkpoint = checkpoint_interval * (reported + 1)
                if elapsed >= max(0.0, time_limit_s - time_margin):
                    break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return best_x.detach().cpu().numpy()
