"""Certified hull-energy queries for the pinned MatterGen evaluator.

For five or more elements, constructing every facet of a reference phase
diagram can take hours. The energy at one composition is instead the minimum
energy convex mixture of those same reference entries. A linear program finds
that mixture without constructing the full hull. Every solution must pass
mass-balance, non-negative-weight, dual-feasibility and optimality checks.

Lower-dimensional queries retain the upstream implementation. Reference
entries, MP2020 corrections, negative above-hull energies and the stability
threshold are unchanged. The numerical core matches the measured full L1
panels; the optional recorder exposes the per-query certificates for audits.
"""
from collections import OrderedDict
from functools import lru_cache
import hashlib
import json
import math
import time
import warnings

import numpy as np
from scipy.optimize import linprog


TOLERANCE = 1e-7


def rows_from_entries(entries):
    return tuple(
        (
            tuple(
                (element.symbol, float(entry.composition.get_atomic_fraction(element)))
                for element in entry.composition.elements
            ),
            float(entry.energy_per_atom),
        )
        for entry in entries if not np.isnan(entry.energy)
    )


def make_problem(rows, symbols):
    vectors = [dict(row[0]) for row in rows]
    matrix = np.array(
        [[row.get(symbol, 0.0) for row in vectors] for symbol in symbols]
        + [[1.0] * len(rows)], dtype=float,
    )
    objective = np.array([row[1] for row in rows], dtype=float)
    if not len(rows) or not np.isfinite(matrix).all() or not np.isfinite(objective).all():
        raise RuntimeError("LP reference rows are absent or non-finite")
    return matrix, objective


def solve_problem(matrix, objective, composition, symbols):
    target = np.array(
        [composition.get_atomic_fraction(symbol) for symbol in symbols] + [1.0]
    )
    started = time.monotonic()
    with warnings.catch_warnings(record=True):
        result = linprog(
            objective, A_eq=matrix, b_eq=target, bounds=(0, None), method="highs",
            options=dict(
                time_limit=20.0, threads=1, primal_feasibility_tolerance=1e-9,
                dual_feasibility_tolerance=1e-9,
            ),
        )
    if not result.success:
        raise RuntimeError(f"LP hull query failed: {result.message}")
    residual = float(np.max(np.abs(matrix @ result.x - target)))
    dual = float(target @ result.eqlin.marginals)
    gap = abs(float(result.fun) - dual)
    dual_violation = float(max(0.0, np.max(matrix.T @ result.eqlin.marginals - objective)))
    minimum_weight = float(result.x.min())
    if (residual > TOLERANCE or gap > TOLERANCE or dual_violation > TOLERANCE
            or minimum_weight < -1e-9):
        raise RuntimeError("LP optimality/feasibility certificate failed")
    return float(result.fun), dict(
        hull_energy_per_atom=float(result.fun),
        max_mass_balance_residual=residual, primal_dual_gap=gap,
        max_dual_violation=dual_violation, minimum_weight=minimum_weight,
        active_reference_terms=int(np.count_nonzero(result.x > 1e-10)),
        solve_sec=time.monotonic() - started,
    )


def install(recorder=None):
    """Install once in the trusted worker; optionally record each certificate.

    A failed or numerically ambiguous query raises an infrastructure error;
    it cannot silently count a candidate as stable or unstable.
    """
    from mattergen.evaluation.metrics.energy import EnergyMetricsCapability
    from mattergen.evaluation.utils.utils import expand_into_subsystems

    original = EnergyMetricsCapability._get_energy_above_hull_per_atom_chemsys
    if hasattr(original, "_task_lp_original"):
        return original._task_lp_original

    @lru_cache
    def query(self, chemsys):
        symbols = sorted(chemsys.split("-"))
        if len(symbols) <= 4:
            return original(self, chemsys)
        started = time.monotonic()
        cache = self.__dict__.setdefault("_task_lp_rows", OrderedDict())
        rows = []
        for subsystem in expand_into_subsystems(chemsys):
            key = "-".join(sorted(subsystem))
            if key in cache:
                selected = cache.pop(key)
                cache[key] = selected
            else:
                selected = rows_from_entries(
                    self.reference_dataset.entries_by_chemsys.get(key, [])
                )
                if selected:
                    cache[key] = selected
                    if len(cache) > 4096:
                        cache.popitem(last=False)
            rows.extend(selected)
        matrix, objective = make_problem(rows, symbols)
        reference_digest = hashlib.sha256(
            json.dumps(rows, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
        reference_sec = time.monotonic() - started
        above_hull = []
        for entry in self.dataset.entries_by_chemsys[chemsys]:
            hull_energy, certificate = solve_problem(
                matrix, objective, entry.composition, symbols
            )
            energy = float(entry.energy_per_atom)
            value = energy - hull_energy
            if not math.isfinite(value):
                raise RuntimeError("LP produced non-finite above-hull energy")
            margin = abs(value - float(self.stability_threshold))
            if margin <= TOLERANCE:
                raise RuntimeError("LP stability decision is within audit tolerance of threshold")
            if recorder is not None:
                recorder(dict(
                    chemical_system=chemsys, dimension=len(symbols),
                    reference_entries=len(rows), reference_rows_sha256=reference_digest,
                    reference_and_matrix_sec=reference_sec,
                    entry_id=str(getattr(entry, "entry_id", "")),
                    formula=entry.composition.formula, candidate_energy_per_atom=energy,
                    energy_above_hull_per_atom=value,
                    stability_threshold=float(self.stability_threshold),
                    threshold_distance=margin, **certificate,
                ))
            above_hull.append(value)
        return above_hull

    query._task_lp_original = original
    EnergyMetricsCapability._get_energy_above_hull_per_atom_chemsys = query
    return original
