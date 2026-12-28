"""Public transformed smooth nonconvex landscape families used by development and grading."""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from numpy_policy import enforce_numpy_policy

enforce_numpy_policy()

import numpy as np  # noqa: E402

LOWER_BOUND = -5.0
UPPER_BOUND = 5.0
EVALUATIONS_PER_DIMENSION = 100
QUERY_BUDGET_BY_DIMENSION = {640: 6_000, 2560: 4_000, 10240: 2_500}
MAX_QUERY_BUDGET = max(QUERY_BUDGET_BY_DIMENSION.values())
REGRET_TARGET_EXPONENTS = tuple(range(13))
REGRET_TARGETS = tuple(10.0**-exponent for exponent in REGRET_TARGET_EXPONENTS)
AXIS_RATIO_LOG10_JITTER = 0.25
SPECTRUM_KINDS = ("log_linear", "log_random", "edge_clustered")
ASYMMETRY_BETAS = (0.0, 0.2, 0.5)
BLOCK_SIZES = (24, 32, 40, 48)
OPTIMAL_VALUE_RANGE = (-50.0, 50.0)
LANDSCAPE_FAMILIES = (
    "transformed_rosenbrock",
    "transformed_quartic_valley",
    "transformed_levy_like",
)
INSTANCE_WALL_SECONDS = {640: 60, 2560: 120, 10240: 210}


@dataclass(frozen=True)
class Stratum:
    dimension: int
    axis_ratio: float
    rotation_kind: str
    block_sizes: tuple[int, ...] = ()
    asymmetry_beta: float = 0.0


# Permuted variable-width orthogonal blocks and asymmetry strengths follow COCO's design.
# Private and public repetition counts are declared by their suite builders.
STRATA: dict[str, Stratum] = {
    f"D{dimension}-C{exponent}-A{int(10 * beta)}": Stratum(
        dimension, 10.0**exponent, "block_permuted", BLOCK_SIZES, beta
    )
    for dimension in INSTANCE_WALL_SECONDS
    for exponent in (2, 4)
    for beta in ASYMMETRY_BETAS
}


def rosenbrock_value_gradient(z: np.ndarray) -> tuple[float, np.ndarray]:
    z = np.asarray(z, dtype=np.float64)
    delta = z[1:] - z[:-1] ** 2
    value = float(np.sum(100.0 * delta**2 + (1.0 - z[:-1]) ** 2))
    gradient = np.zeros_like(z)
    gradient[:-1] += -400.0 * z[:-1] * delta - 2.0 * (1.0 - z[:-1])
    gradient[1:] += 200.0 * delta
    return value, gradient


def quartic_valley_value_gradient(z: np.ndarray) -> tuple[float, np.ndarray]:
    z = np.asarray(z, dtype=np.float64)
    pairs = len(z) // 2
    even = z[: 2 * pairs : 2]
    odd = z[1 : 2 * pairs : 2]
    delta = even**2 - odd
    u = even - 1.0
    v = odd - 1.0
    u2 = u * u
    u4 = u2 * u2
    value = float(
        np.sum(
            delta**2
            + 0.1 * u2
            + 0.05 * np.log1p(u4)
            + 0.15 * (1.0 - np.cos(2.0 * v))
        )
    )
    gradient = np.zeros_like(z)
    gradient[: 2 * pairs : 2] = (
        4.0 * even * delta + 0.2 * u + 0.2 * (u * u2) / (1.0 + u4)
    )
    gradient[1 : 2 * pairs : 2] = -2.0 * delta + 0.3 * np.sin(2.0 * v)
    if len(z) % 2:
        tail = z[-1] - 1.0
        value += float(tail * tail)
        gradient[-1] = 2.0 * tail
    return value, gradient


def levy_like_value_gradient(z: np.ndarray) -> tuple[float, np.ndarray]:
    z = np.asarray(z, dtype=np.float64)
    # w = 1 + (z - 1) / 4 = 1 + t, so sin^2(pi * w) == sin^2(pi * t) with exact zero at z = 1.
    t = 0.25 * (z - 1.0)
    s = np.sin(np.pi * t)
    c = np.cos(np.pi * t)
    s2 = s * s
    value = float(
        np.sum(s2) + np.sum(t[:-1] ** 2 * (1.0 + 2.0 * s2[1:])) + t[-1] ** 2
    )
    grad_t = 2.0 * np.pi * s * c
    grad_t[:-1] += 2.0 * t[:-1] * (1.0 + 2.0 * s2[1:])
    grad_t[1:] += (t[:-1] ** 2) * (4.0 * np.pi * s[1:] * c[1:])
    grad_t[-1] += 2.0 * t[-1]
    return value, 0.25 * grad_t


_FAMILY_EVALUATORS = {
    "transformed_rosenbrock": rosenbrock_value_gradient,
    "transformed_quartic_valley": quartic_valley_value_gradient,
    "transformed_levy_like": levy_like_value_gradient,
}


def _orthogonal(rng: np.random.Generator, dimension: int) -> np.ndarray:
    raw = rng.normal(size=(dimension, dimension))
    rotation, triangular = np.linalg.qr(raw)
    signs = np.sign(np.diag(triangular))
    signs[signs == 0.0] = 1.0
    return rotation * signs[None, :]


def _axis_scale_payload(rng: np.random.Generator, spec: Stratum) -> dict:
    log10_ratio = float(
        rng.uniform(
            np.log10(spec.axis_ratio) - AXIS_RATIO_LOG10_JITTER,
            np.log10(spec.axis_ratio) + AXIS_RATIO_LOG10_JITTER,
        )
    )
    axis_ratio = 10.0**log10_ratio
    spectrum_kind = SPECTRUM_KINDS[int(rng.integers(len(SPECTRUM_KINDS)))]
    if spectrum_kind == "log_linear":
        positions = np.linspace(-0.5, 0.5, spec.dimension)
    elif spectrum_kind == "log_random":
        positions = np.concatenate(
            ([-0.5, 0.5], rng.uniform(-0.5, 0.5, spec.dimension - 2))
        )
    else:
        positions = np.concatenate(
            ([-0.5, 0.5], rng.beta(0.45, 0.45, spec.dimension - 2) - 0.5)
        )
    positions -= float(np.mean(positions))
    axis_scale = np.exp(positions * np.log(axis_ratio))
    rng.shuffle(axis_scale)
    return {
        "nominal_axis_ratio": spec.axis_ratio,
        "realized_axis_ratio": float(np.max(axis_scale) / np.min(axis_scale)),
        "spectrum_kind": spectrum_kind,
        "axis_scale": axis_scale.tolist(),
    }


def _sample_block_widths(
    rng: np.random.Generator, dimension: int, choices: tuple[int, ...]
) -> list[int]:
    min_choice = min(choices)
    widths: list[int] = []
    remaining = dimension
    while remaining > 0:
        valid = [w for w in choices if remaining == w or remaining - w >= min_choice]
        if not valid:
            raise ValueError(
                f"dimension {dimension} cannot be partitioned by block sizes {choices}"
            )
        width = int(valid[int(rng.integers(len(valid)))])
        widths.append(width)
        remaining -= width
    widths.sort()
    return widths


def _rotation_payload(rng: np.random.Generator, spec: Stratum) -> dict:
    if spec.rotation_kind == "dense":
        return {
            "rotation_kind": "dense",
            "rotation_matrix": _orthogonal(rng, spec.dimension).tolist(),
        }
    if spec.rotation_kind != "block_permuted":
        raise ValueError(f"unsupported rotation kind: {spec.rotation_kind}")
    if not spec.block_sizes:
        raise ValueError("block_permuted rotation requires block sizes")
    widths = _sample_block_widths(rng, spec.dimension, spec.block_sizes)
    blocks = [_orthogonal(rng, width).tolist() for width in widths]
    return {
        "rotation_kind": "block_permuted",
        "rotation_block_sizes": widths,
        "rotation_blocks": blocks,
        "rotation_left_permutation": rng.permutation(spec.dimension).tolist(),
        "rotation_right_permutation": rng.permutation(spec.dimension).tolist(),
    }


def _block_groups(instance: dict) -> list[tuple[int, int, np.ndarray]]:
    cached = instance.get("_block_groups")
    if cached is not None:
        return cached
    sizes = instance["rotation_block_sizes"]
    blocks = instance["rotation_blocks"]
    groups: list[tuple[int, int, np.ndarray]] = []
    offset = idx = 0
    for width, run in groupby(sizes, int):
        count = sum(1 for _ in run)
        span = width * count
        groups.append(
            (offset, offset + span, np.asarray(blocks[idx : idx + count], dtype=np.float64))
        )
        offset += span
        idx += count
    return groups


def _rotate(
    instance: dict, vector: np.ndarray, *, transpose: bool = False
) -> np.ndarray:
    kind = instance["rotation_kind"]
    if kind == "dense":
        matrix = np.asarray(instance["rotation_matrix"], dtype=np.float64)
        return (matrix.T if transpose else matrix) @ vector
    if kind != "block_permuted":
        raise ValueError(f"unsupported rotation kind: {kind}")

    left = np.asarray(instance["rotation_left_permutation"], dtype=np.int64)
    right = np.asarray(instance["rotation_right_permutation"], dtype=np.int64)
    dimension = int(instance["dimension"])
    groups = _block_groups(instance)
    if transpose:
        src = np.empty(dimension, dtype=np.float64)
        src[left] = vector
    else:
        src = vector[right]
    rotated = np.empty(dimension, dtype=np.float64)
    subscripts = "bij,bi->bj" if transpose else "bij,bj->bi"
    for start, end, arr in groups:
        chunk = src[start:end].reshape(-1, arr.shape[1])
        rotated[start:end] = np.einsum(
            subscripts, arr, chunk, optimize=True
        ).reshape(-1)
    if transpose:
        result = np.empty(dimension, dtype=np.float64)
        result[right] = rotated
        return result
    return rotated[left]


def prepare_instance(instance: dict) -> dict:
    """Materialize oracle arrays once; this does not change their values."""
    prepared = dict(instance)
    for name in ("shift", "axis_scale", "rotation_matrix"):
        if name in prepared:
            prepared[name] = np.asarray(prepared[name], dtype=np.float64)
    for name in ("rotation_left_permutation", "rotation_right_permutation"):
        if name in prepared:
            prepared[name] = np.asarray(prepared[name], dtype=np.int64)
    if "rotation_blocks" in prepared:
        prepared["_block_groups"] = _block_groups(prepared)
    if "warp_rotation" in prepared:
        prepared["warp_rotation"] = prepare_instance(prepared["warp_rotation"])
    return prepared


def coordinate_transform(
    instance: dict, coordinates: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """BBOB asymmetry and its positive derivative; this map is C1, not C2."""
    coordinates = np.asarray(coordinates, dtype=np.float64)
    beta = float(instance.get("asymmetry_beta", 0.0))
    if not 0.0 <= beta <= 0.5:
        raise ValueError("asymmetry beta must lie in [0, 0.5]")
    if beta == 0.0:
        return coordinates, np.ones_like(coordinates)
    strength = beta * np.linspace(0.0, 1.0, len(coordinates))
    transformed = coordinates.copy()
    derivative = np.ones_like(coordinates)
    positive = coordinates > 0.0
    value = coordinates[positive]
    log_value = np.log(value)
    factor = strength[positive] * np.sqrt(value)
    multiplier = np.exp(factor * log_value)
    transformed[positive] = value * multiplier
    derivative[positive] = multiplier * (1.0 + factor * (1.0 + 0.5 * log_value))
    return transformed, derivative


def evaluate(instance: dict, x: np.ndarray) -> tuple[float, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    dimension = int(instance["dimension"])
    if x.shape != (dimension,):
        raise ValueError(f"expected shape ({dimension},), got {x.shape}")
    family = instance["family"]
    canonical_eval = _FAMILY_EVALUATORS.get(family)
    if canonical_eval is None:
        raise ValueError(f"unsupported landscape family: {family}")
    shift = np.asarray(instance["shift"], dtype=np.float64)
    axis_scale = np.asarray(instance["axis_scale"], dtype=np.float64)
    objective_scale = float(instance["objective_scale"])
    f_star = float(instance.get("f_star", 0.0))

    centered = x - shift
    inner = instance["warp_rotation"] if instance.get("asymmetry_beta", 0.0) else None
    argument = _rotate(inner, centered) if inner else centered
    warped, derivative = coordinate_transform(instance, argument)
    if inner:
        warped = _rotate(inner, warped, transpose=True)
    z = np.ones(dimension, dtype=np.float64) + _rotate(instance, warped / axis_scale)
    value, gradient_z = canonical_eval(z)
    gradient_warped = _rotate(instance, gradient_z, transpose=True) / axis_scale
    if inner:
        gradient = _rotate(
            inner, derivative * _rotate(inner, gradient_warped), transpose=True
        )
    else:
        gradient = derivative * gradient_warped
    return f_star + objective_scale * value, objective_scale * gradient


def query_budget(instance_or_dimension: dict | int) -> int:
    dimension = (
        int(instance_or_dimension["dimension"])
        if isinstance(instance_or_dimension, dict)
        else int(instance_or_dimension)
    )
    if dimension in QUERY_BUDGET_BY_DIMENSION:
        return QUERY_BUDGET_BY_DIMENSION[dimension]
    return min(EVALUATIONS_PER_DIMENSION * dimension, MAX_QUERY_BUDGET)


def instance_wall_sec(instance: dict) -> float:
    """The 36 complete-panel case caps sum to 4,680 seconds."""
    return float(INSTANCE_WALL_SECONDS[int(instance["dimension"])])


def normalized_regret(
    value: object, normalizer: float, f_star: float
) -> float:
    try:
        regret = max(float(value) - float(f_star), 0.0) / max(float(normalizer), 1e-12)
    except (TypeError, ValueError):
        return float("inf")
    return regret if np.isfinite(regret) else float("inf")


def record_target_hits(
    target_hits: list[int | None],
    value: object,
    normalizer: float,
    query_index: int,
    f_star: float,
) -> None:
    """Record the first query reaching each public normalized-regret target."""
    if len(target_hits) != len(REGRET_TARGETS):
        raise ValueError("target-hit vector has the wrong length")
    if query_index <= 0:
        raise ValueError("query index must be positive")
    regret = normalized_regret(value, normalizer, f_star)
    for index, target in enumerate(REGRET_TARGETS):
        if target_hits[index] is None and regret <= target:
            target_hits[index] = int(query_index)


def target_hitting_auc(
    target_hits: list[int | None] | tuple[int | None, ...], budget: int
) -> float:
    """Discrete area under the fraction-of-targets-reached query curve."""
    if budget <= 0 or len(target_hits) != len(REGRET_TARGETS):
        raise ValueError("invalid target-hit trace")
    total = 0.0
    previous_hit = 0
    missed_easier_target = False
    for hit in target_hits:
        if hit is None:
            missed_easier_target = True
            continue
        if missed_easier_target:
            raise ValueError(
                "a harder target cannot be hit after an easier target is missed"
            )
        if isinstance(hit, bool) or not isinstance(hit, (int, np.integer)):
            raise ValueError("target hit must be an integer query index")
        query_index = int(hit)
        if query_index < 1 or query_index > budget or query_index < previous_hit:
            raise ValueError("target-hit query indices are invalid")
        total += (budget - query_index + 1) / budget
        previous_hit = query_index
    return total / len(REGRET_TARGETS)


def make_instance(
    seed: int,
    dimension: int | None = None,
    *,
    stratum: str | None = None,
    instance_id: str | None = None,
    family: str = "transformed_rosenbrock",
) -> dict:
    """Create one deterministic realization without retaining its source seed."""
    if family not in _FAMILY_EVALUATORS:
        raise ValueError(f"unsupported landscape family: {family}")
    if stratum is not None:
        try:
            spec = STRATA[stratum]
        except KeyError as exc:
            raise ValueError(f"unknown stratum: {stratum}") from exc
        if dimension is not None and dimension != spec.dimension:
            raise ValueError("dimension disagrees with stratum")
    else:
        if dimension is None:
            raise ValueError("dimension or stratum is required")
        custom_dimension = int(dimension)
        rotation_kind = (
            "dense"
            if custom_dimension <= 64 or custom_dimension % 8 != 0
            else "block_permuted"
        )
        block_sizes = () if rotation_kind == "dense" else BLOCK_SIZES
        spec = Stratum(custom_dimension, 1e2, rotation_kind, block_sizes)
        stratum = "custom"

    rng = np.random.default_rng(seed)
    objective_scale = float(10.0 ** rng.uniform(-0.75, 0.75))
    f_star = float(rng.uniform(*OPTIMAL_VALUE_RANGE))
    while f_star == 0.0:
        f_star = float(rng.uniform(*OPTIMAL_VALUE_RANGE))
    instance = {
        "schema_version": 5,
        "family": family,
        "instance_id": instance_id or f"public-nc-{seed}",
        "stratum": stratum,
        "dimension": spec.dimension,
        "bounds": [LOWER_BOUND, UPPER_BOUND],
        "shift": rng.uniform(-3.0, 3.0, size=spec.dimension).tolist(),
        "objective_scale": objective_scale,
        "f_star": f_star,
        **_axis_scale_payload(rng, spec),
        **_rotation_payload(rng, spec),
        "coordinate_warp": "conjugated_bbob_asymmetric" if spec.asymmetry_beta else "identity",
        "asymmetry_beta": spec.asymmetry_beta,
    }
    if spec.asymmetry_beta:
        instance["warp_rotation"] = {
            "dimension": spec.dimension,
            **_rotation_payload(rng, spec),
        }
    # Normalize in canonical z-space. Sampling x-space would make stronger axis
    # scaling inflate the denominator and perversely make ill-conditioned cases
    # easier to score.
    canonical_eval = _FAMILY_EVALUATORS[family]
    scale_rng = np.random.default_rng(seed ^ 0x5EED5EED5EED5EED)
    values = [
        canonical_eval(scale_rng.uniform(-2.0, 2.0, spec.dimension))[0]
        for _ in range(128)
    ]
    instance["normalizer"] = max(objective_scale * float(np.median(values)), 1e-12)
    return instance


def load_instance(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        instance = json.load(handle)
    if instance.get("family") not in _FAMILY_EVALUATORS:
        raise ValueError("unsupported landscape family")
    if int(instance.get("schema_version", 0)) != 5:
        raise ValueError("unsupported instance schema")
    return instance
