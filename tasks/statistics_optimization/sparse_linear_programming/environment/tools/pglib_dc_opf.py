"""Deterministic PGLib-OPF MATPOWER to multi-period DC-OPF LP conversion.

PGLib case data is distributed under CC-BY-4.0.  This module performs a
documented transformation into a continuous linear program: DC nodal balance,
branch thermal limits, generator bounds, inter-period ramp limits, and a
piecewise-linear epigraph of the published convex generation cost.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

from lp_protocol import LPInput, normalize


_MATRIX_START = re.compile(r"^\s*mpc\.(bus|gen|branch|gencost)\s*=\s*\[\s*$")


@dataclass(frozen=True)
class MatpowerCase:
    base_mva: float
    bus: np.ndarray
    gen: np.ndarray
    branch: np.ndarray
    gencost: np.ndarray
    source_sha256: str


def _rows(lines: list[str], start: int) -> tuple[np.ndarray, int]:
    parsed: list[list[float]] = []
    width: int | None = None
    for index in range(start, len(lines)):
        raw = lines[index].split("%", 1)[0].strip()
        if not raw:
            continue
        if raw == "];":
            if not parsed:
                raise ValueError("MATPOWER matrix is empty")
            return np.asarray(parsed, dtype=np.float64), index + 1
        raw = raw.rstrip(";").strip()
        values = [float(token) for token in raw.split()]
        if width is None:
            width = len(values)
        if not values or len(values) != width:
            raise ValueError("MATPOWER matrix has inconsistent row widths")
        parsed.append(values)
    raise ValueError("unterminated MATPOWER matrix")


def load_matpower(path: Path) -> MatpowerCase:
    """Parse the four numeric matrices needed from a static PGLib case file."""

    payload = path.resolve(strict=True).read_bytes()
    text = payload.decode("utf-8")
    base_match = re.search(r"^\s*mpc\.baseMVA\s*=\s*([^;]+);", text, re.MULTILINE)
    if base_match is None:
        raise ValueError("MATPOWER case has no baseMVA")
    base_mva = float(base_match.group(1))
    if not np.isfinite(base_mva) or base_mva <= 0.0:
        raise ValueError("baseMVA must be finite and positive")

    lines = text.splitlines()
    matrices: dict[str, np.ndarray] = {}
    index = 0
    while index < len(lines):
        match = _MATRIX_START.match(lines[index])
        if match is None:
            index += 1
            continue
        name = match.group(1)
        if name in matrices:
            raise ValueError(f"duplicate MATPOWER matrix: {name}")
        matrices[name], index = _rows(lines, index + 1)
    missing = sorted({"bus", "gen", "branch", "gencost"} - set(matrices))
    if missing:
        raise ValueError(f"MATPOWER case is missing matrices: {missing}")
    if matrices["bus"].shape[1] < 13:
        raise ValueError("bus matrix does not implement MATPOWER v2 columns")
    if matrices["gen"].shape[1] < 10:
        raise ValueError("gen matrix does not implement MATPOWER v2 columns")
    if matrices["branch"].shape[1] < 13:
        raise ValueError("branch matrix does not implement MATPOWER v2 columns")
    if matrices["gencost"].shape[0] < matrices["gen"].shape[0]:
        raise ValueError("gencost has fewer active-power rows than gen")
    return MatpowerCase(
        base_mva=base_mva,
        bus=matrices["bus"],
        gen=matrices["gen"],
        branch=matrices["branch"],
        gencost=matrices["gencost"][: matrices["gen"].shape[0]],
        source_sha256=hashlib.sha256(payload).hexdigest(),
    )


def _cost_lines(row: np.ndarray, pmin: float, pmax: float, segments: int) -> tuple[np.ndarray, np.ndarray]:
    model = int(row[0])
    count = int(row[3])
    if count <= 0 or row.size < 4 + count:
        raise ValueError("invalid MATPOWER gencost row")
    data = row[4 : 4 + count]
    if model == 2:
        if count > 3:
            raise ValueError("only linear or quadratic polynomial costs are supported")
        coefficients = np.pad(data, (3 - count, 0))
        quadratic, linear, constant = coefficients
        if quadratic < -1e-12:
            raise ValueError("non-convex quadratic generation cost is unsupported")
        knots = np.linspace(pmin, pmax, segments)
        slopes = 2.0 * quadratic * knots + linear
        intercepts = constant - quadratic * knots * knots
        # Linear costs and fixed-output generators have one distinct tangent.
        # Repeating that row for every requested knot only pads the model.
        lines = np.unique(np.column_stack((slopes, intercepts)), axis=0)
        slopes, intercepts = lines[:, 0], lines[:, 1]
        return slopes, intercepts
    if model == 1:
        if count < 2 or row.size < 4 + 2 * count:
            raise ValueError("invalid piecewise-linear generation cost")
        points = row[4 : 4 + 2 * count].reshape(count, 2)
        dx = np.diff(points[:, 0])
        if np.any(dx <= 0.0):
            raise ValueError("piecewise-linear cost breakpoints must increase")
        slopes = np.diff(points[:, 1]) / dx
        if np.any(np.diff(slopes) < -1e-10):
            raise ValueError("non-convex piecewise-linear generation cost is unsupported")
        intercepts = points[:-1, 1] - slopes * points[:-1, 0]
        return slopes, intercepts
    raise ValueError(f"unsupported MATPOWER gencost model: {model}")


def _midpoint_slope(row: np.ndarray, pmin: float, pmax: float) -> float:
    """A subgradient at the actual dispatch midpoint, independent of knot count."""

    midpoint = (pmin + pmax) / 2.0
    model, count = int(row[0]), int(row[3])
    # Validate convexity and the cost representation through the common parser.
    slopes, _ = _cost_lines(row, pmin, pmax, 2)
    if model == 2:
        quadratic, linear, _ = np.pad(row[4 : 4 + count], (3 - count, 0))
        return float(2.0 * quadratic * midpoint + linear)
    points = row[4 : 4 + 2 * count].reshape(count, 2)
    segment = np.searchsorted(points[:, 0], midpoint, side="right") - 1
    return float(slopes[np.clip(segment, 0, len(slopes) - 1)])


def build_multi_period_dc_lp(
    case: MatpowerCase,
    *,
    periods: int,
    demand_multipliers: np.ndarray | None = None,
    cost_segments: int = 6,
    default_ramp_fraction: float = 0.25,
    period_minutes: float = 60.0,
    cost_mode: str = "epigraph",
) -> LPInput:
    """Convert to DC economic dispatch in per-unit power, with hourly steps.

    Power, thermal/ramp bounds and nodal demand use the published baseMVA.
    Phase angles remain radians. Cost epigraph variables are dollars per hour
    divided by baseMVA; the objective integrates costs over the period duration.
    This is the usual per-unit network coordinate system, with the exact same
    physical feasible set and objective as the corresponding MW formulation.

    Feasibility is checked separately: a feasible AC case need not have a
    feasible DC approximation, especially after a demand perturbation.
    """

    if periods <= 0:
        raise ValueError("periods must be positive")
    if cost_segments < 2 or cost_segments > 32:
        raise ValueError("cost_segments must lie in [2, 32]")
    if cost_mode not in {"epigraph", "midpoint_linear"}:
        raise ValueError("cost_mode must be epigraph or midpoint_linear")
    if not 0.0 < default_ramp_fraction <= 1.0:
        raise ValueError("default_ramp_fraction must lie in (0, 1]")
    if not np.isfinite(period_minutes) or period_minutes <= 0:
        raise ValueError("period_minutes must be finite and positive")
    if demand_multipliers is None:
        multipliers = np.ones(periods, dtype=np.float64)
    else:
        multipliers = np.asarray(demand_multipliers, dtype=np.float64)
    if multipliers.shape != (periods,) or not np.all(np.isfinite(multipliers)):
        raise ValueError("demand_multipliers must be a finite vector of length periods")
    if np.any(multipliers <= 0.0):
        raise ValueError("demand multipliers must be positive")

    bus_ids = case.bus[:, 0].astype(np.int64)
    if len(np.unique(bus_ids)) != len(bus_ids):
        raise ValueError("bus identifiers must be unique")
    bus_index = {int(identifier): index for index, identifier in enumerate(bus_ids)}

    gen_mask = case.gen[:, 7] > 0.0
    gen = case.gen[gen_mask]
    gencost = case.gencost[gen_mask]
    if gen.size == 0:
        raise ValueError("case has no active generators")
    gen_bus = np.asarray([bus_index.get(int(value), -1) for value in gen[:, 0]], dtype=np.int64)
    if np.any(gen_bus < 0):
        raise ValueError("active generator references an unknown bus")
    pmax = gen[:, 8].astype(np.float64)
    pmin = gen[:, 9].astype(np.float64)
    if np.any(~np.isfinite(pmin)) or np.any(~np.isfinite(pmax)) or np.any(pmin > pmax):
        raise ValueError("generator active-power bounds are invalid")

    branch = case.branch[case.branch[:, 10] > 0.0]
    if branch.size == 0:
        raise ValueError("case has no active finite-reactance branches")
    if np.any(~np.isfinite(branch[:, 3])) or np.any(np.abs(branch[:, 3]) <= 1e-12):
        raise ValueError("active zero/nonfinite-reactance branches need an explicit bus-contraction model")
    branch_from = np.asarray([bus_index.get(int(value), -1) for value in branch[:, 0]], dtype=np.int64)
    branch_to = np.asarray([bus_index.get(int(value), -1) for value in branch[:, 1]], dtype=np.int64)
    if np.any(branch_from < 0) or np.any(branch_to < 0):
        raise ValueError("active branch references an unknown bus")
    tap = branch[:, 8].copy()
    tap[np.abs(tap) <= 1e-12] = 1.0
    susceptance = 1.0 / (branch[:, 3] * tap)
    shift = np.deg2rad(branch[:, 9])
    rate = branch[:, 5].copy() / case.base_mva
    finite_rate = np.isfinite(rate) & (rate > 0.0)

    n_bus = len(bus_ids)
    n_gen = len(gen)
    cost_models = [_cost_lines(row, lo, hi, cost_segments) for row, lo, hi in zip(gencost, pmin, pmax)]
    epigraph_generators = [
        index for index, (slopes, _) in enumerate(cost_models)
        if cost_mode == "epigraph" and len(slopes) > 1
    ]
    per_period = n_bus + n_gen + len(epigraph_generators)
    cost_weight = case.base_mva * period_minutes / 60.0
    # Affine costs belong directly in c. Preserve their constant contribution
    # with one fixed coordinate because the binary LP ABI has no c0 field.
    constant_cost = (
        sum(intercepts[0] for slopes, intercepts in cost_models if len(slopes) == 1)
        * periods * period_minutes / 60.0
        if cost_mode == "epigraph" else 0.0
    )
    variables = periods * per_period + int(constant_cost != 0.0)

    objective = np.zeros(variables, dtype=np.float64)
    variable_lower = np.full(variables, -np.inf, dtype=np.float64)
    variable_upper = np.full(variables, np.inf, dtype=np.float64)
    if constant_cost != 0.0:
        objective[-1] = constant_cost
        variable_lower[-1] = variable_upper[-1] = 1.0
    row_parts: list[np.ndarray] = []
    col_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    lower_parts: list[np.ndarray] = []
    upper_parts: list[np.ndarray] = []
    row_cursor = 0

    def append_block(rows: np.ndarray, cols: np.ndarray, vals: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> None:
        nonlocal row_cursor
        row_parts.append(np.asarray(rows, dtype=np.int64) + row_cursor)
        col_parts.append(np.asarray(cols, dtype=np.int64))
        val_parts.append(np.asarray(vals, dtype=np.float64))
        lower_parts.append(np.asarray(lower, dtype=np.float64))
        upper_parts.append(np.asarray(upper, dtype=np.float64))
        row_cursor += len(lower)

    demand = case.bus[:, 2].astype(np.float64) / case.base_mva
    shunt = case.bus[:, 4].astype(np.float64) / case.base_mva
    graph = sparse.coo_matrix((np.ones(len(branch)), (branch_from, branch_to)), shape=(n_bus, n_bus))
    count, components = sparse.csgraph.connected_components(graph, directed=False)
    reference_buses = []
    for component in range(count):
        members = np.flatnonzero(components == component)
        published = members[case.bus[members, 1] == 3.0]
        reference_buses.append(int(published[0] if published.size else members[0]))

    for period in range(periods):
        offset = period * per_period
        theta = offset
        power = offset + n_bus
        cost = power + n_gen if cost_mode == "epigraph" else None
        # One phase reference per connected island; all other angle bounds are
        # the published branch differences, not an arbitrary absolute box.
        for reference_bus in reference_buses:
            variable_lower[theta + reference_bus] = 0.0
            variable_upper[theta + reference_bus] = 0.0
        variable_lower[power : power + n_gen] = pmin / case.base_mva
        variable_upper[power : power + n_gen] = pmax / case.base_mva
        if cost is not None:
            objective[cost : cost + len(epigraph_generators)] = cost_weight
            for generator, (slopes, _) in enumerate(cost_models):
                if len(slopes) == 1:
                    objective[power + generator] = cost_weight * slopes[0]
        else:
            objective[power : power + n_gen] = cost_weight * np.asarray(
                [_midpoint_slope(row, lo, hi) for row, lo, hi in zip(gencost, pmin, pmax)]
            )

        # Nodal balance: generation - net DC export = scaled demand.
        balance_rows = [gen_bus]
        balance_cols = [power + np.arange(n_gen)]
        balance_vals = [np.ones(n_gen)]
        edge_rows = np.concatenate((branch_from, branch_from, branch_to, branch_to))
        edge_cols = np.concatenate((theta + branch_from, theta + branch_to, theta + branch_from, theta + branch_to))
        edge_vals = np.concatenate((-susceptance, susceptance, susceptance, -susceptance))
        balance_rows.append(edge_rows)
        balance_cols.append(edge_cols)
        balance_vals.append(edge_vals)
        # Fixed shunt conductance is consumed at the DC model's unit voltage;
        # changing demand does not scale the network's shunt admittance.
        rhs = demand * multipliers[period] + shunt
        np.add.at(rhs, branch_from, -susceptance * shift)
        np.add.at(rhs, branch_to, susceptance * shift)
        append_block(
            np.concatenate(balance_rows),
            np.concatenate(balance_cols),
            np.concatenate(balance_vals),
            rhs,
            rhs,
        )

        # Published RATE_A thermal bounds for in-service branches.
        selected = np.flatnonzero(finite_rate)
        count = len(selected)
        thermal_rows = np.repeat(np.arange(count, dtype=np.int64), 2)
        thermal_cols = np.column_stack((theta + branch_from[selected], theta + branch_to[selected])).reshape(-1)
        thermal_vals = np.column_stack((susceptance[selected], -susceptance[selected])).reshape(-1)
        shifted = susceptance[selected] * shift[selected]
        append_block(thermal_rows, thermal_cols, thermal_vals, -rate[selected] + shifted, rate[selected] + shifted)

        # MATPOWER ANGMIN/ANGMAX constrain theta_from - theta_to in degrees;
        # zero/zero and bounds at +/-360 denote unconstrained differences.
        angle_min, angle_max = branch[:, 11], branch[:, 12]
        angle_enabled = ((angle_min != 0.0) | (angle_max != 0.0)) & (
            (angle_min > -360.0) | (angle_max < 360.0)
        )
        selected = np.flatnonzero(angle_enabled)
        if selected.size:
            count = len(selected)
            lo = np.where(angle_min[selected] > -360.0, np.deg2rad(angle_min[selected]), -np.inf)
            hi = np.where(angle_max[selected] < 360.0, np.deg2rad(angle_max[selected]), np.inf)
            append_block(
                np.repeat(np.arange(count), 2),
                np.column_stack((theta + branch_from[selected], theta + branch_to[selected])).reshape(-1),
                np.tile([1.0, -1.0], count), lo, hi,
            )

        if cost is not None and epigraph_generators:
            # Convex cost epigraph z >= slope*p + intercept.
            cost_row_count = sum(len(cost_models[index][0]) for index in epigraph_generators)
            ep_rows = np.repeat(np.arange(cost_row_count, dtype=np.int64), 2)
            ep_cols = np.empty(2 * cost_row_count, dtype=np.int64)
            ep_vals = np.empty(2 * cost_row_count, dtype=np.float64)
            ep_lower = np.empty(cost_row_count, dtype=np.float64)
            cursor = 0
            for epigraph, generator in enumerate(epigraph_generators):
                slopes, intercepts = cost_models[generator]
                length = len(slopes)
                target = slice(cursor, cursor + length)
                ep_cols[2 * cursor : 2 * (cursor + length) : 2] = cost + epigraph
                ep_cols[2 * cursor + 1 : 2 * (cursor + length) : 2] = power + generator
                ep_vals[2 * cursor : 2 * (cursor + length) : 2] = 1.0
                ep_vals[2 * cursor + 1 : 2 * (cursor + length) : 2] = -slopes
                ep_lower[target] = intercepts / case.base_mva
                cursor += length
            append_block(
                ep_rows,
                ep_cols,
                ep_vals,
                ep_lower,
                np.full(cost_row_count, np.inf),
            )

        if period:
            previous_power = power - per_period
            fallback_ramp = default_ramp_fraction * (period_minutes / 60.0) * (pmax - pmin)
            if gen.shape[1] > 17:
                published_ramp = gen[:, 17]
                ramp = np.where(
                    np.isfinite(published_ramp) & (published_ramp > 0.0),
                    published_ramp * (period_minutes / 10.0),
                    fallback_ramp,
                )
            else:
                ramp = fallback_ramp
            ramp = ramp / case.base_mva
            ramp_rows = np.repeat(np.arange(n_gen, dtype=np.int64), 2)
            ramp_cols = np.column_stack((power + np.arange(n_gen), previous_power + np.arange(n_gen))).reshape(-1)
            ramp_vals = np.tile(np.asarray([1.0, -1.0]), n_gen)
            append_block(ramp_rows, ramp_cols, ramp_vals, -ramp, ramp)

    rows = np.concatenate(row_parts)
    cols = np.concatenate(col_parts)
    values = np.concatenate(val_parts)
    matrix = sparse.coo_matrix((values, (rows, cols)), shape=(row_cursor, variables)).tocsr()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    return normalize(
        LPInput(
            matrix=matrix,
            objective=objective,
            constraint_lower=np.concatenate(lower_parts),
            constraint_upper=np.concatenate(upper_parts),
            variable_lower=variable_lower,
            variable_upper=variable_upper,
        )
    )


def conversion_manifest(
    case: MatpowerCase,
    lp: LPInput,
    *,
    periods: int,
    cost_segments: int,
    cost_mode: str = "epigraph",
    period_minutes: float = 60.0,
    default_ramp_fraction: float = 0.25,
) -> dict[str, object]:
    """Return public provenance without leaking any private panel transform."""

    return {
        "schema_version": 1,
        "source": "PGLib-OPF v23.07",
        "source_license": "CC-BY-4.0",
        "source_sha256": case.source_sha256,
        "transformation": (
            "multi_period_dc_opf_piecewise_cost_epigraph_v4"
            if cost_mode == "epigraph"
            else "multi_period_dc_opf_midpoint_linearized_cost_v3"
        ),
        "periods": int(periods),
        "cost_segments": int(cost_segments),
        "cost_mode": cost_mode,
        "power_units": "per_unit_on_published_baseMVA",
        "phase_units": "radians",
        "objective_units": "USD_over_dispatch_horizon",
        "base_mva": case.base_mva,
        "period_minutes": period_minutes,
        "default_ramp_fraction": default_ramp_fraction,
        "default_ramp_units": "fraction_of_dispatch_range_per_hour",
        "rows": int(lp.matrix.shape[0]),
        "columns": int(lp.matrix.shape[1]),
        "nonzeros": int(lp.matrix.nnz),
    }
