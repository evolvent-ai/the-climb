#!/usr/bin/env python3
"""L1 reference driver: augmented-Lagrangian + NGOpt (the ConStellaration
paper's optimization baseline, arXiv:2506.19583) for P2 and P3.

This drives the PINNED upstream library that is baked into the task image
(``proximafusion/constellaration@112b20ae``, importable from both
``/opt/constellaration-venv`` and the agent's ``/app/.venv``): the forward
model, the augmented-Lagrangian state machinery, and the per-candidate
``objective_constraints`` oracle all come from
``constellaration.optimization``. The outer loop is re-wired here (closely
following ``constellaration/optimization/augmented_lagrangian_runner.py::run``
and ``optimization_examples/launch_alm_{simple_to_build,mhd_stable}_
stellarator.py``) because the upstream runner only *prints* its progress — it
returns nothing and persists nothing — while a reference rung needs to (a)
use a best-effort wall-clock budget and (b) save the optimized boundaries in the
submission format. After either problem finishes, the available P2/P3 parts
are validated and atomically assembled into the canonical artifact.

Problems:
- ``--problem p2``: ``SimpleToBuildQIStellarator`` — one ALM run from the
  paper's NAE initial guess; writes the best feasible-so-far boundary to
  ``<out>/p2_boundary.json`` and refreshes ``--submission-path``.
- ``--problem p3``: ``MHDStableQIStellarator`` — one ALM run per aspect-ratio
  upper bound (paper recipe: sweep the AR constraint to trace the Pareto
  front), budget split evenly; collects every feasible outer iterate, then
  writes a greedy max-hypervolume subset of at most 32 boundaries to
  ``<out>/p3_boundaries.json`` and refreshes ``--submission-path``.

Feasibility here is judged on the optimization-fidelity forward model (the
same low/very-low fidelity presets the paper's examples use); the grader
re-evaluates at high fidelity, where marginal boundaries may lose feasibility.
That gap is one reason this driver cannot by itself establish a signed rung.

Usage (inside the task image; expensive — hours of 48-way CPU):

    mkdir /app/runs/alm-seed123-campaign1
    python run_alm.py --problem p2 --budget-hours 6 --seed 123 --out-dir /app/runs/alm-seed123-campaign1
    python run_alm.py --problem p3 --budget-hours 6 --seed 123 --out-dir /app/runs/alm-seed123-campaign1

Use a new parts directory for every campaign. The assembler deliberately
preserves the other problem's checkpoint, so reusing an old directory would
mix results from different campaigns.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time
from concurrent import futures

import jax.numpy as jnp
import nevergrad
import numpy as np

import constellaration.forward_model as forward_model
import constellaration.optimization.augmented_lagrangian as al
import constellaration.optimization.augmented_lagrangian_runner as runner
import constellaration.optimization.settings as optimization_settings
import constellaration.problems as problems
from constellaration import initial_guess as init
from constellaration.geometry import surface_rz_fourier as rz_fourier
from constellaration.mhd import vmec_settings as vmec_settings_module
from constellaration.utils import pytree, seed_util

from assemble_submission import assemble_submission

# P3 hypervolume bookkeeping (mirrors problems.MHDStableQIStellarator._score).
REFERENCE_POINT = (1.0, 20.0)
MAX_P3_BOUNDARIES = 32
TASK_FEASIBILITY_TOLERANCE = 1e-2

# Paper-recipe AR-bound sweep for P3 (optimization_examples/
# launch_alm_mhd_stable_stellarator.py::ASPECT_RATIO_UPPER_BOUNDS).
P3_ASPECT_RATIO_UPPER_BOUNDS = (6.0, 8.0, 10.0, 12.0)


def task_feasibility(problem, metrics) -> float:
    """Return the task's normalized feasibility, or infinity on bad metrics."""
    if metrics is None:
        return float("inf")
    try:
        value = float(problem.compute_feasibility(metrics))
    except (AssertionError, TypeError, ValueError):
        return float("inf")
    return value if np.isfinite(value) else float("inf")


def is_task_feasible(iterate: dict) -> bool:
    """Pure task-output gate shared by P2 and P3 selection."""
    return iterate["task_feasibility"] <= TASK_FEASIBILITY_TOLERANCE


def build_settings(problem_name: str, workers: int, maxit: int) -> optimization_settings.OptimizationSettings:
    """Task-adapted settings derived from the pinned example scripts."""
    if problem_name == "p2":
        fidelity = "low_fidelity"
        bounds_initial = 0.5
        budget_increment = 260
        penalty_parameters_max = 1e9
    else:
        fidelity = "very_low_fidelity"
        bounds_initial = 0.33
        budget_increment = 300
        penalty_parameters_max = 1e8
    return optimization_settings.OptimizationSettings(
        max_poloidal_mode=4,
        max_toroidal_mode=4,
        infinity_norm_spectrum_scaling=1.5,
        optimizer_settings=optimization_settings.AugmentedLagrangianMethodSettings(
            maxit=maxit,
            oracle_settings=optimization_settings.NevergradSettings(
                num_workers=workers,
                budget_initial=1500,
                budget_max=20000,
                budget_increment=budget_increment,
                max_time=None,  # the driver enforces the global deadline itself
                batch_mode=False,
            ),
            penalty_parameters_initial=10,
            bounds_initial=bounds_initial,
            augmented_lagrangian_settings=al.AugmentedLagrangianSettings(
                constraint_violation_tolerance_reduction_factor=0.8,
                penalty_parameters_increase_factor=5,
                bounds_reduction_factor=0.95,
                penalty_parameters_max=penalty_parameters_max,
                bounds_min=0.05,
            ),
        ),
        forward_model_settings=forward_model.ConstellarationSettings(
            vmec_preset_settings=vmec_settings_module.VmecPresetSettings(
                fidelity=fidelity,
            )
        ),
    )


def initial_boundary(problem_name: str) -> rz_fourier.SurfaceRZFourier:
    """NAE initial guesses derived from the pinned example scripts."""
    if problem_name == "p2":
        return init.generate_nae(
            aspect_ratio=10,
            max_elongation=5.0,
            rotational_transform=0.25 * 3,
            mirror_ratio=0.25,
            n_field_periods=3,
            max_poloidal_mode=1,
            max_toroidal_mode=1,
        )
    return init.generate_nae(
        aspect_ratio=20.0 * 0.25 * 3,
        max_elongation=4.0,
        rotational_transform=0.25 * 3,
        mirror_ratio=0.25,
        n_field_periods=3,
        max_poloidal_mode=1,
        max_toroidal_mode=1,
    )


def alm_optimize(
    boundary: rz_fourier.SurfaceRZFourier,
    settings: optimization_settings.OptimizationSettings,
    problem,
    aspect_ratio_upper_bound: float | None,
    deadline: float,
) -> list[dict]:
    """One ALM run (upstream runner.run's loop + deadline + iterate capture).

    Returns one record per outer iterate: ``{"boundary": <SurfaceRZFourier>,
    "objective": float, "max_violation": float, "metrics": ... | None}``.
    """
    opt = settings.optimizer_settings
    assert isinstance(opt, optimization_settings.AugmentedLagrangianMethodSettings)

    # --- preparation derived from upstream runner.run (lines 142-166) ---
    boundary = rz_fourier.set_max_mode_numbers(
        surface=boundary,
        max_poloidal_mode=settings.max_poloidal_mode,
        max_toroidal_mode=settings.max_toroidal_mode,
    )
    mask = rz_fourier.build_mask(
        boundary,
        max_poloidal_mode=settings.max_poloidal_mode,
        max_toroidal_mode=settings.max_toroidal_mode,
    )
    initial, unravel_and_unmask_fn = pytree.mask_and_ravel(pytree=boundary, mask=mask)
    scale = rz_fourier.compute_infinity_norm_spectrum_scaling_fun(
        poloidal_modes=boundary.poloidal_modes.flatten(),
        toroidal_modes=boundary.toroidal_modes.flatten(),
        alpha=settings.infinity_norm_spectrum_scaling,
    ).reshape(boundary.poloidal_modes.shape)
    scale = jnp.array(np.concatenate([scale[mask.r_cos], scale[mask.z_sin]]))
    x0 = jnp.array(initial) / scale

    (objective, constraints), metrics0 = runner.objective_constraints(
        x0, scale, problem, unravel_and_unmask_fn,
        settings.forward_model_settings, aspect_ratio_upper_bound,
    )
    state = al.AugmentedLagrangianState(
        x=jnp.copy(x0),
        multipliers=jnp.zeros_like(constraints),
        penalty_parameters=jnp.ones_like(constraints),
        objective=objective,
        constraints=constraints,
        bounds=jnp.ones_like(x0) * opt.bounds_initial,
    )

    def record(state, metrics) -> dict:
        return {
            "boundary": unravel_and_unmask_fn(jnp.asarray(state.x * scale)),
            "objective": float(state.objective),
            "max_violation": float(jnp.max(state.constraints)),
            "task_feasibility": task_feasibility(problem, metrics),
            "metrics": metrics,
        }

    iterates = [record(state, metrics0)]
    mp_context = multiprocessing.get_context("forkserver")
    budget = opt.oracle_settings.budget_initial

    for k in range(opt.maxit):
        if time.time() >= deadline:
            print(f"[alm] deadline hit before outer iteration {k}; stopping")
            break

        parametrization = nevergrad.p.Array(
            init=np.array(state.x),
            lower=np.array(state.x - state.bounds),
            upper=np.array(state.x + state.bounds),
        )
        parametrization.random_state.set_state(np.random.get_state())  # noqa: NPY002
        oracle = nevergrad.optimizers.NGOpt(
            parametrization=parametrization,
            budget=budget,
            num_workers=opt.oracle_settings.num_workers,
        )
        oracle.suggest(np.array(state.x))

        # --- inner NGOpt loop: upstream runner.run lines 208-272, with the
        # best-effort invocation deadline in place of oracle_settings.max_time ---
        with futures.ProcessPoolExecutor(
            max_workers=opt.oracle_settings.num_workers, mp_context=mp_context,
        ) as executor:
            rest_budget = budget
            running: list[tuple[futures.Future, object]] = []
            deadline_expired = False
            while (rest_budget or running) and time.time() < deadline:
                while (
                    len(running) < min(opt.oracle_settings.num_workers, rest_budget)
                    and time.time() < deadline
                ):
                    candidate = oracle.ask()
                    fut = executor.submit(
                        runner.objective_constraints,
                        jnp.array(candidate.value), scale, problem,
                        unravel_and_unmask_fn, settings.forward_model_settings,
                        aspect_ratio_upper_bound,
                    )
                    running.append((fut, candidate))
                    rest_budget -= 1
                return_when = (
                    futures.ALL_COMPLETED if opt.oracle_settings.batch_mode
                    else futures.FIRST_COMPLETED
                )
                remaining = deadline - time.time()
                if remaining <= 0:
                    deadline_expired = True
                    break
                done, _ = futures.wait(
                    [f for f, _ in running],
                    timeout=remaining,
                    return_when=return_when,
                )
                if not done:
                    deadline_expired = True
                    for fut, _ in running:
                        fut.cancel()
                    break
                for fut, candidate in running:
                    if fut in done:
                        (obj_k, cons_k), _ = fut.result()
                        oracle.tell(
                            candidate,
                            al.augmented_lagrangian_function(obj_k, cons_k, state).item(),
                        )
                running = [(f, c) for f, c in running if f not in done]
            if deadline_expired or time.time() >= deadline:
                for fut, _ in running:
                    fut.cancel()
            else:
                x = oracle.provide_recommendation().value

        # ProcessPoolExecutor shutdown can wait for work that had already
        # started. Do not launch the extra recommendation evaluation if that
        # best-effort shutdown consumed the remaining invocation budget.
        if deadline_expired or time.time() >= deadline:
            print(f"[alm] deadline reached during outer iteration {k}; stopping")
            break

        (objective, constraints), metrics = runner.objective_constraints(
            jnp.asarray(x), scale, problem, unravel_and_unmask_fn,
            settings.forward_model_settings, aspect_ratio_upper_bound,
        )
        state = al.update_augmented_lagrangian_state(
            x=jnp.copy(jnp.asarray(x)),
            objective=objective,
            constraints=constraints,
            state=state,
            settings=opt.augmented_lagrangian_settings,
        )
        budget = int(jnp.minimum(
            opt.oracle_settings.budget_max,
            budget + opt.oracle_settings.budget_increment,
        ))
        iterates.append(record(state, metrics))
        print(
            f"[alm] outer {k + 1}: objective={iterates[-1]['objective']:.6f} "
            f"max_violation={iterates[-1]['max_violation']:.6f} "
            f"time_left={deadline - time.time():.0f}s"
        )
    return iterates


def best_feasible(iterates: list[dict]) -> dict:
    """Best task-feasible iterate, else least task-infeasible fallback.

    ALM's raw constraints and optional P3 aspect-ratio sweep constraint drive
    optimization, but the persisted artifact must use the task's public
    normalized-violation gate (<=1%).
    """
    feasible = [it for it in iterates if is_task_feasible(it)]
    if feasible:
        return min(feasible, key=lambda it: it["objective"])
    return min(
        iterates,
        key=lambda it: (it["task_feasibility"], it["objective"]),
    )


def hypervolume(points: list[tuple[float, float]]) -> float:
    """2-D minimization HV vs REFERENCE_POINT (sorted Pareto sweep)."""
    rx, ry = REFERENCE_POINT
    area, best_y = 0.0, ry
    for x, y in sorted(p for p in points if p[0] < rx and p[1] < ry):
        if y < best_y:
            area += (rx - x) * (best_y - y)
            best_y = y
    return area


def greedy_hv_subset(candidates: list[dict], k: int) -> list[dict]:
    """Greedy max-HV-gain subset (same selection rule as the maintainer
    release tool that produced public_reference/selection_k32.json)."""
    remaining = list(candidates)
    chosen: list[dict] = []
    pts: list[tuple[float, float]] = []
    current = 0.0
    while remaining and len(chosen) < k:
        best_gain, best_c = None, None
        for c in remaining:
            gain = hypervolume(pts + [c["point"]]) - current
            if best_gain is None or gain > best_gain:
                best_gain, best_c = gain, c
        pts.append(best_c["point"])
        current += best_gain
        chosen.append(best_c)
        remaining.remove(best_c)
    print(f"[alm] p3 subset: {len(chosen)} boundaries, driver-fidelity HV {current:.3f}")
    return chosen


def dump_boundary(boundary: rz_fourier.SurfaceRZFourier) -> dict:
    """Submission-format JSON dict (dataset_utils.py uses the same dump)."""
    return boundary.model_dump(mode="json")


def refresh_submission(args) -> None:
    receipt = assemble_submission(
        args.out_dir, args.submission_path, args.interface_path
    )
    print(
        "[alm] canonical {output}: p2_present={p2_present} p3_count={p3_count} "
        "size={size_bytes} sha256={sha256}".format(**receipt)
    )


def run_p2(args, deadline: float) -> None:
    problem = problems.SimpleToBuildQIStellarator()
    settings = build_settings("p2", args.workers, args.maxit)
    iterates = alm_optimize(initial_boundary("p2"), settings, problem, None, deadline)
    best = best_feasible(iterates)
    out = os.path.join(args.out_dir, "p2_boundary.json")
    with open(out, "w") as f:
        json.dump(dump_boundary(best["boundary"]), f, indent=2, sort_keys=True)
        f.write("\n")
    print(
        f"[alm] p2 done: objective={best['objective']:.6f} "
        f"max_violation={best['max_violation']:.6f} -> {out}"
    )
    refresh_submission(args)


def run_p3(args, deadline: float) -> None:
    problem = problems.MHDStableQIStellarator()
    settings = build_settings("p3", args.workers, args.maxit)
    total = deadline - time.time()
    candidates: list[dict] = []
    for i, ar_bound in enumerate(P3_ASPECT_RATIO_UPPER_BOUNDS):
        sub_deadline = time.time() + (deadline - time.time()) / (
            len(P3_ASPECT_RATIO_UPPER_BOUNDS) - i
        )
        print(f"[alm] p3 run AR<={ar_bound} (budget {sub_deadline - time.time():.0f}s "
              f"of {total:.0f}s total)")
        iterates = alm_optimize(
            initial_boundary("p3"), settings, problem, ar_bound, sub_deadline
        )
        for it in iterates:
            m = it["metrics"]
            if is_task_feasible(it) and m is not None:
                candidates.append(
                    {
                        "boundary": it["boundary"],
                        "point": (
                            -m.minimum_normalized_magnetic_gradient_scale_length,
                            m.aspect_ratio,
                        ),
                    }
                )
    if not candidates:
        print("[alm] p3: no feasible iterate found; writing an empty list "
              "(P3 scores 0 — rerun with a larger budget)")
    chosen = greedy_hv_subset(candidates, MAX_P3_BOUNDARIES)
    out = os.path.join(args.out_dir, "p3_boundaries.json")
    with open(out, "w") as f:
        json.dump([dump_boundary(c["boundary"]) for c in chosen], f,
                  indent=2, sort_keys=True)
        f.write("\n")
    print(f"[alm] p3 done: {len(chosen)} boundaries -> {out}")
    refresh_submission(args)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ALM+NGOpt reference driver (ConStellaration paper baseline)"
    )
    parser.add_argument("--problem", choices=("p2", "p3"), required=True)
    parser.add_argument("--budget-hours", type=float, default=6.0,
                        help="wall-clock budget for this invocation (default 6)")
    parser.add_argument("--seed", type=int, default=123,
                        help="seed_everything seed (examples use 123)")
    parser.add_argument("--out-dir", default="/app/submission",
                        help="where p2_boundary.json / p3_boundaries.json are written")
    parser.add_argument("--submission-path", default="/app/submission.json",
                        help="canonical artifact refreshed after this run")
    parser.add_argument("--interface-path",
                        help="public interface.py path (normally auto-detected)")
    parser.add_argument("--workers", type=int, default=48,
                        help="parallel forward-model evaluations (paper: 48; == task cpus)")
    parser.add_argument("--maxit", type=int, default=50,
                        help="max outer ALM iterations (examples: 50)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    seed_util.seed_everything(args.seed)
    deadline = time.time() + args.budget_hours * 3600.0
    if args.problem == "p2":
        run_p2(args, deadline)
    else:
        run_p3(args, deadline)


if __name__ == "__main__":
    main()
