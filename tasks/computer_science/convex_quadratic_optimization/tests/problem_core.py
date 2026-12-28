"""Structured convex-QCQP family, compact case IO, and independent arithmetic."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from numpy_policy import enforce_numpy_policy

enforce_numpy_policy()

import numpy as np  # noqa: E402

CHECKPOINT_PROTOCOL_MAGIC = b"QPAUC001"
MAX_REPORTED_CHECKPOINTS = 12
QUALITY_CLOSURE_TARGETS = tuple(index / 10.0 for index in range(1, 11))


@dataclass(frozen=True)
class CaseSpec:
    name: str
    dimension: int
    num_constraints: int
    rank: int
    objective_diag_min: float
    objective_zero_fraction: float
    objective_factor_scale: float
    constraint_diag_log10_min: float
    constraint_diag_log10_max: float
    constraint_factor_scale: float
    constraint_linear_scale: float
    row_scale_log10_min: float
    row_scale_log10_max: float
    constraint_row_correlation: float
    active_fraction: float
    near_active_fraction: float
    bound_active_fraction: float
    operator_family: str = "diagonal_low_rank"


# Each structured profile has n*m*rank = 1,073,741,824. The joint factor
# dimension varies from 8,256 to 32,896, changing Newton factorization cost
# while holding the dominant matrix-vector work and host storage comparable.
PROFILES: dict[str, CaseSpec] = {
    "J-A": CaseSpec(
        "J-A",
        131_072,
        128,
        64,
        1e-10,
        0.0,
        0.012,
        -6.0,
        -3.0,
        0.010,
        0.018,
        -0.5,
        0.5,
        0.25,
        0.40,
        0.70,
        0.0,
    ),
    "J-B": CaseSpec(
        "J-B",
        65_536,
        256,
        64,
        1e-10,
        0.05,
        0.012,
        -7.0,
        -3.0,
        0.010,
        0.018,
        -1.0,
        1.0,
        0.06,
        0.80,
        0.95,
        0.0,
    ),
    "J-C": CaseSpec(
        "J-C",
        65_536,
        128,
        128,
        1e-12,
        0.35,
        0.010,
        -7.0,
        -3.0,
        0.012,
        0.018,
        -1.0,
        1.0,
        0.50,
        0.65,
        0.90,
        0.05,
    ),
    "J-D": CaseSpec(
        "J-D",
        32_768,
        256,
        128,
        1e-11,
        0.15,
        0.012,
        -7.0,
        -3.0,
        0.016,
        0.020,
        -3.0,
        3.0,
        0.70,
        0.75,
        0.90,
        0.30,
    ),
    "J-E": CaseSpec(
        "J-E",
        32_768,
        256,
        128,
        1e-11,
        0.15,
        0.012,
        -7.0,
        -3.0,
        0.016,
        0.020,
        -3.0,
        3.0,
        0.99,
        0.95,
        1.0,
        0.30,
    ),
    "J-F": CaseSpec(
        "J-F",
        65_536,
        128,
        128,
        1e-14,
        0.80,
        0.010,
        -13.0,
        -9.0,
        0.050,
        0.005,
        -1.0,
        1.0,
        0.25,
        0.65,
        0.90,
        0.10,
    ),
}

# Dense PSD controls follow the random orthogonal spectrum construction in the
# rAPDB paper (n=1000, m=10, eigenvalues in [0,100]). KKT planting and active-set
# controls are benchmark adaptations, documented in case_design.md.
for label, active_fraction, bound_fraction in (
    ("RAPDB-DENSE-INTERIOR", 0.4, 0.0),
    ("RAPDB-DENSE-BOUND", 0.8, 0.1),
):
    PROFILES[label] = CaseSpec(
        label,
        1000,
        10,
        1000,
        0.0,
        1.0,
        1.0,
        0.0,
        0.0,
        1.0,
        1.0,
        0.0,
        0.0,
        0.0,
        active_fraction,
        0.5,
        bound_fraction,
        "orthogonal_dense",
    )


_FLOAT_METADATA = (
    "objective_diag_min",
    "objective_zero_fraction",
    "objective_factor_scale",
    "constraint_diag_log10_min",
    "constraint_diag_log10_max",
    "constraint_factor_scale",
    "constraint_linear_scale",
    "row_scale_log10_min",
    "row_scale_log10_max",
    "constraint_row_correlation",
)


def metadata_for(spec: CaseSpec, coefficient_seed: int) -> dict:
    raw = asdict(spec)
    return {
        "schema_version": 4,
        "profile": raw.pop("name"),
        "dimension": raw.pop("dimension"),
        "num_constraints": raw.pop("num_constraints"),
        "rank": raw.pop("rank"),
        "operator_family": raw.pop("operator_family"),
        "coefficient_seed": int(coefficient_seed),
        **{key: raw[key] for key in _FLOAT_METADATA},
    }


def _dense_coefficients(metadata: dict) -> dict[str, np.ndarray]:
    n, m = int(metadata["dimension"]), int(metadata["num_constraints"])
    rng = np.random.default_rng(int(metadata["coefficient_seed"]))

    def factor():
        rotation, triangular = np.linalg.qr(rng.normal(size=(n, n)))
        signs = np.where(np.diag(triangular) < 0.0, -1.0, 1.0)
        rotation *= signs[None, :]
        spectrum = rng.uniform(0.0, 100.0, n)
        spectrum[0] = 0.0
        return np.sqrt(spectrum)[:, None] * rotation.T

    return {
        "objective_diag": np.zeros(n),
        "objective_factor": factor(),
        "constraint_diag": np.zeros((m, n)),
        "constraint_factor": np.stack([factor() for _ in range(m)]),
        "constraint_linear": rng.normal(size=(m, n)),
        "row_scale": np.ones(m),
    }


def generate_coefficients(metadata: dict) -> dict[str, np.ndarray]:
    """Regenerate all PSD operators from public self-describing metadata."""
    if metadata.get("operator_family", "diagonal_low_rank") == "orthogonal_dense":
        return _dense_coefficients(metadata)
    n = int(metadata["dimension"])
    m = int(metadata["num_constraints"])
    rank = int(metadata["rank"])
    rng = np.random.default_rng(int(metadata["coefficient_seed"]))

    minimum = float(metadata["objective_diag_min"])
    objective_diag = np.geomspace(max(minimum, 1e-300), 1.0, n)
    rng.shuffle(objective_diag)
    zero_count = int(round(float(metadata["objective_zero_fraction"]) * n))
    if zero_count:
        objective_diag[:zero_count] = 0.0
        rng.shuffle(objective_diag)
    objective_factor = rng.normal(
        0.0,
        float(metadata["objective_factor_scale"]) / np.sqrt(rank),
        size=(rank, n),
    )
    constraint_diag = 10.0 ** rng.uniform(
        float(metadata["constraint_diag_log10_min"]),
        float(metadata["constraint_diag_log10_max"]),
        size=(m, n),
    )
    constraint_factor = rng.normal(
        0.0,
        float(metadata["constraint_factor_scale"]) / np.sqrt(rank),
        size=(m, rank, n),
    )
    constraint_linear = rng.normal(
        0.0, float(metadata["constraint_linear_scale"]), size=(m, n)
    )
    correlation = float(metadata["constraint_row_correlation"])
    if not 0.0 <= correlation < 1.0:
        raise ValueError("constraint row correlation must be in [0,1)")
    if correlation:
        shared_diag = 10.0 ** rng.uniform(
            float(metadata["constraint_diag_log10_min"]),
            float(metadata["constraint_diag_log10_max"]),
            size=n,
        )
        shared_factor = rng.normal(
            0.0,
            float(metadata["constraint_factor_scale"]) / np.sqrt(rank),
            size=(rank, n),
        )
        shared_linear = rng.normal(
            0.0, float(metadata["constraint_linear_scale"]), size=n
        )
        constraint_diag *= 1.0 - correlation
        constraint_diag += correlation * shared_diag[None, :]
        constraint_factor *= np.sqrt(1.0 - correlation)
        constraint_factor += np.sqrt(correlation) * shared_factor[None, :, :]
        constraint_linear *= np.sqrt(1.0 - correlation)
        constraint_linear += np.sqrt(correlation) * shared_linear[None, :]
    row_scale = 10.0 ** rng.uniform(
        float(metadata["row_scale_log10_min"]),
        float(metadata["row_scale_log10_max"]),
        size=m,
    )
    constraint_diag *= row_scale[:, None]
    constraint_factor *= np.sqrt(row_scale)[:, None, None]
    constraint_linear *= row_scale[:, None]
    return {
        "objective_diag": objective_diag,
        "objective_factor": objective_factor,
        "constraint_diag": constraint_diag,
        "constraint_factor": constraint_factor,
        "constraint_linear": constraint_linear,
        "row_scale": row_scale,
    }


def _scalar(raw: dict, name: str):
    value = raw[name]
    return value.item() if hasattr(value, "item") else value


def load_case(path: str | Path, *, coefficients: bool = True) -> dict:
    with np.load(path, allow_pickle=False) as raw_file:
        raw = {key: raw_file[key] for key in raw_file.files}
    if int(_scalar(raw, "schema_version")) != 4:
        raise ValueError("unsupported QCQP case schema")
    metadata = {
        "schema_version": 4,
        "profile": str(_scalar(raw, "profile")),
        "operator_family": str(_scalar(raw, "operator_family"))
        if "operator_family" in raw
        else "diagonal_low_rank",
        "dimension": int(_scalar(raw, "dimension")),
        "num_constraints": int(_scalar(raw, "num_constraints")),
        "rank": int(_scalar(raw, "rank")),
        "coefficient_seed": int(_scalar(raw, "coefficient_seed")),
        **{name: float(_scalar(raw, name)) for name in _FLOAT_METADATA},
        "lower_bound": float(_scalar(raw, "lower_bound")),
        "upper_bound": float(_scalar(raw, "upper_bound")),
    }
    result = {
        **metadata,
        "objective_linear": np.asarray(raw["objective_linear"], dtype=np.float64),
        "constraint_rhs": np.asarray(raw["constraint_rhs"], dtype=np.float64),
        "constraint_scale": np.asarray(raw["constraint_scale"], dtype=np.float64),
    }
    if coefficients:
        names = (
            "objective_diag",
            "objective_factor",
            "constraint_diag",
            "constraint_factor",
            "constraint_linear",
            "row_scale",
        )
        if metadata["operator_family"] == "orthogonal_dense":
            # The realized matrices are frozen so LAPACK/hardware cannot change
            # the problem when candidates reload it or between entry points.
            result.update(
                {name: np.asarray(raw[name], dtype=np.float64) for name in names}
            )
        else:
            result.update(generate_coefficients(metadata))
    return result


def save_case(path: str | Path, case: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        schema_version=np.int64(4),
        profile=np.str_(case["profile"]),
        operator_family=np.str_(case.get("operator_family", "diagonal_low_rank")),
        dimension=np.int64(case["dimension"]),
        num_constraints=np.int64(case["num_constraints"]),
        rank=np.int64(case["rank"]),
        coefficient_seed=np.uint64(case["coefficient_seed"]),
        **{name: np.float64(case[name]) for name in _FLOAT_METADATA},
        lower_bound=np.float64(case["lower_bound"]),
        upper_bound=np.float64(case["upper_bound"]),
        **(
            {
                name: np.asarray(case[name], dtype=np.float64)
                for name in (
                    "objective_diag",
                    "objective_factor",
                    "constraint_diag",
                    "constraint_factor",
                    "constraint_linear",
                    "row_scale",
                )
            }
            if case.get("operator_family") == "orthogonal_dense"
            else {}
        ),
        objective_linear=np.asarray(case["objective_linear"], dtype=np.float64),
        constraint_rhs=np.asarray(case["constraint_rhs"], dtype=np.float64),
        constraint_scale=np.asarray(case["constraint_scale"], dtype=np.float64),
    )


def objective_value_gradient(case: dict, x: np.ndarray) -> tuple[float, np.ndarray]:
    diag = case["objective_diag"]
    factor = case["objective_factor"]
    projected = factor @ x
    value = 0.5 * float(np.dot(diag * x, x)) + 0.5 * float(np.dot(projected, projected))
    value += float(np.dot(case["objective_linear"], x))
    gradient = diag * x + factor.T @ projected + case["objective_linear"]
    return value, gradient


def constraint_values(case: dict, x: np.ndarray) -> np.ndarray:
    projected = np.einsum("mrn,n->mr", case["constraint_factor"], x, optimize=True)
    quadratic = 0.5 * (case["constraint_diag"] @ (x * x))
    quadratic += 0.5 * np.sum(projected * projected, axis=1)
    return quadratic + case["constraint_linear"] @ x - case["constraint_rhs"]


def evaluate_point(case: dict, x: np.ndarray) -> dict[str, float]:
    point = np.asarray(x, dtype=np.float64)
    n = int(case["dimension"])
    if point.shape != (n,) or not np.all(np.isfinite(point)):
        return {
            "valid": 0.0,
            "objective": float("inf"),
            "max_violation": float("inf"),
            "box_violation": float("inf"),
        }
    lower, upper = float(case["lower_bound"]), float(case["upper_bound"])
    box_violation = max(
        float(np.max(lower - point, initial=0.0)),
        float(np.max(point - upper, initial=0.0)),
        0.0,
    ) / max(upper - lower, 1e-12)
    objective, _ = objective_value_gradient(case, point)
    values = constraint_values(case, point)
    max_violation = float(
        np.max(np.maximum(values, 0.0) / case["constraint_scale"], initial=0.0)
    )
    return {
        "valid": 1.0,
        "objective": objective,
        "max_violation": max_violation,
        "box_violation": box_violation,
    }


def build_case(
    spec: CaseSpec,
    coefficient_seed: int,
    planting_seed: int,
    *,
    reference_floor: float = 1e-14,
) -> tuple[dict, dict]:
    """Construct a compact case and a convex-KKT optimum certificate."""
    metadata = metadata_for(spec, coefficient_seed)
    coefficients = generate_coefficients(metadata)
    n, m = spec.dimension, spec.num_constraints
    rng = np.random.default_rng(planting_seed)
    lower, upper = (
        (-10.0, 10.0) if spec.operator_family == "orthogonal_dense" else (-2.0, 2.0)
    )
    x_star = np.clip(rng.normal(0.0, 0.45, size=n), -1.5, 1.5)

    lower_dual = np.zeros(n, dtype=np.float64)
    upper_dual = np.zeros(n, dtype=np.float64)
    bound_count = int(round(spec.bound_active_fraction * n))
    if bound_count:
        bound_indices = rng.choice(n, size=bound_count, replace=False)
        split = bound_count // 2
        lower_indices, upper_indices = bound_indices[:split], bound_indices[split:]
        x_star[lower_indices] = lower
        x_star[upper_indices] = upper
        lower_dual[lower_indices] = rng.uniform(0.05, 0.4, size=len(lower_indices))
        upper_dual[upper_indices] = rng.uniform(0.05, 0.4, size=len(upper_indices))

    active_count = max(1, min(m - 1, int(round(spec.active_fraction * m))))
    active = np.sort(rng.choice(m, size=active_count, replace=False))
    normalized_dual = np.zeros(m, dtype=np.float64)
    normalized_dual[active] = rng.uniform(0.15, 0.8, size=active_count)
    dual = normalized_dual / coefficients["row_scale"]

    projected = np.einsum(
        "mrn,n->mr", coefficients["constraint_factor"], x_star, optimize=True
    )
    lhs = 0.5 * (coefficients["constraint_diag"] @ (x_star * x_star))
    lhs += 0.5 * np.sum(projected * projected, axis=1)
    lhs += coefficients["constraint_linear"] @ x_star
    constraint_rhs = lhs.copy()
    inactive = np.setdiff1d(np.arange(m), active)
    near_count = int(round(spec.near_active_fraction * len(inactive)))
    rng.shuffle(inactive)
    near, far = inactive[:near_count], inactive[near_count:]
    if len(near):
        constraint_rhs[near] += coefficients["row_scale"][near] * 10.0 ** rng.uniform(
            -6.0, -2.0, size=len(near)
        )
    if len(far):
        constraint_rhs[far] += coefficients["row_scale"][far] * rng.uniform(
            0.5, 4.0, size=len(far)
        )
    # Scale only from public problem coefficients. Using the planted point here
    # would turn an otherwise innocuous normalizer into an active-set side channel.
    constraint_scale = coefficients["row_scale"] + np.abs(constraint_rhs)

    objective_projected = coefficients["objective_factor"] @ x_star
    objective_gradient_without_linear = coefficients["objective_diag"] * x_star
    objective_gradient_without_linear += (
        coefficients["objective_factor"].T @ objective_projected
    )
    constraint_lagrangian = (dual @ coefficients["constraint_diag"]) * x_star
    constraint_lagrangian += dual @ coefficients["constraint_linear"]
    constraint_lagrangian += np.einsum(
        "m,mrn,mr->n",
        dual,
        coefficients["constraint_factor"],
        projected,
        optimize=True,
    )
    objective_linear = (
        -objective_gradient_without_linear
        - constraint_lagrangian
        + lower_dual
        - upper_dual
    )

    case = {
        **metadata,
        **coefficients,
        "objective_linear": objective_linear,
        "constraint_rhs": constraint_rhs,
        "constraint_scale": constraint_scale,
        "lower_bound": lower,
        "upper_bound": upper,
    }
    objective_star, objective_gradient = objective_value_gradient(case, x_star)
    constraints = constraint_values(case, x_star)
    stationarity = objective_gradient + constraint_lagrangian - lower_dual + upper_dual
    zero = np.zeros(n, dtype=np.float64)
    objective_zero, _ = objective_value_gradient(case, zero)
    zero_constraints = constraint_values(case, zero)
    initial_error = max(
        max((objective_zero - objective_star) / (1.0 + abs(objective_star)), 0.0),
        float(np.max(np.maximum(zero_constraints, 0.0) / constraint_scale)),
        1e-12,
    )
    certificate = {
        "x_star": x_star,
        "dual": dual,
        "lower_dual": lower_dual,
        "upper_dual": upper_dual,
        "objective_star": float(objective_star),
        "initial_error": float(initial_error),
        "reference_floor": float(reference_floor),
        "stationarity_inf": float(np.max(np.abs(stationarity), initial=0.0)),
        "max_constraint": float(np.max(constraints, initial=-np.inf)),
        "complementarity_inf": float(np.max(np.abs(dual * constraints), initial=0.0)),
        "bound_complementarity_inf": max(
            float(np.max(np.abs(lower_dual * (x_star - lower)), initial=0.0)),
            float(np.max(np.abs(upper_dual * (upper - x_star)), initial=0.0)),
        ),
        "min_objective_eigenvalue_lower_bound": float(
            np.min(coefficients["objective_diag"], initial=np.inf)
        ),
    }
    return case, certificate


def save_certificate(path: str | Path, certificate: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **certificate)
