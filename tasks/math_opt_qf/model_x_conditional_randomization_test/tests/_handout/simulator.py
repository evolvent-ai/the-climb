"""Public matched-pair DGPs for route-adaptive conditional-independence testing."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

SCIENTIFIC_LEVEL = 1
ALL_CONTINUOUS_Z = True


@dataclass(frozen=True)
class Stratum:
    name: str
    z_family: str
    variable_mode: str
    route: str
    dimension: str
    shift: str
    channel: str
    stress: bool = False


STRATA = (
    Stratum(
        "dev_gaussian_linear",
        "gaussian",
        "continuous",
        "x_correct",
        "low",
        "mild",
        "linear",
    ),
    Stratum(
        "dev_gaussian_outcome",
        "gaussian",
        "continuous",
        "y_correct",
        "medium",
        "moderate",
        "quadratic",
    ),
    Stratum(
        "dev_sparse_binary_x",
        "sparse",
        "binary_x",
        "generator_linear",
        "medium",
        "moderate",
        "linear",
    ),
    Stratum(
        "dev_sparse_binary_y",
        "sparse",
        "binary_y",
        "generator_nonlinear",
        "high",
        "strong",
        "threshold",
    ),
    Stratum(
        "dev_gaussian_mixed",
        "gaussian",
        "mixed",
        "both_approximate",
        "high",
        "moderate",
        "tail",
    ),
    Stratum(
        "dev_sparse_outcome",
        "sparse",
        "continuous",
        "y_correct",
        "low",
        "strong",
        "quadratic",
    ),
)
DECLARED_FORMAL_ROUTE = "generator_exact"
STRATA = tuple(
    replace(spec, route=DECLARED_FORMAL_ROUTE, variable_mode="continuous")
    for spec in STRATA
)
REGIMES = tuple(spec.name for spec in STRATA)
OVERLAP_TILT = {"mild": 0.0, "moderate": 0.0, "strong": 0.0}
OVERLAP_DENSITY_RATIO_MIN = 1.0 - max(OVERLAP_TILT.values())
OVERLAP_DENSITY_RATIO_MAX = 1.0 + max(OVERLAP_TILT.values())


def _dimension(rng: np.random.Generator, level: str) -> int:
    ranges = {"low": (4, 8), "medium": (9, 17), "high": (18, 33)}
    low, high = ranges[level]
    return int(rng.integers(low, high))


def _base_z(rng: np.random.Generator, n: int, d: int, family: str) -> np.ndarray:
    if family == "sparse":
        z = rng.normal(size=(n, d))
        z[:, 1:] += 0.18 * z[:, :-1]
    else:
        z = rng.normal(size=(n, d))
    return z


def _sample_z(
    rng: np.random.Generator,
    n: int,
    d: int,
    family: str,
    target: bool,
    shift: str,
    direction: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    if not target:
        z = _base_z(rng, n, d, family)
    else:
        delta = OVERLAP_TILT[shift]
        accepted: list[np.ndarray] = []
        count = 0
        while count < n:
            proposals = _base_z(rng, max(64, 2 * (n - count)), d, family)
            probability = (1.0 + delta * np.tanh(proposals @ direction)) / (1.0 + delta)
            retained = proposals[rng.random(len(proposals)) < probability]
            accepted.append(retained)
            count += len(retained)
        z = np.vstack(accepted)[:n]
    z_types = ["continuous"] * d
    if not ALL_CONTINUOUS_Z and d >= 4:
        z[:, -1] = (z[:, -1] > 0.0).astype(np.float64)
        z_types[-1] = "binary"
        z[:, -2] = np.digitize(z[:, -2], (-0.65, 0.0, 0.65)).astype(np.float64)
        z_types[-2] = "ordinal"
    return z, z_types


def _standardize(z: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(z, dtype=np.float64), -4.0, 4.0)


def _nuisance(
    z: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    route: str,
    target: bool,
    shift_size: float,
) -> tuple[np.ndarray, np.ndarray]:
    standardized = _standardize(z)
    fx = standardized @ ax
    fy = standardized @ ay
    if route not in {"x_correct", "generator_linear"}:
        fx += 0.55 * np.sin(standardized[:, 0])
        fx += 0.30 * standardized[:, 1] * standardized[:, 2]
    if route not in {"y_correct"}:
        fy += 0.50 * (standardized[:, 1] ** 2 - 1.0)
        fy += 0.30 * np.cos(standardized[:, 2])
    if route == "both_approximate":
        fx += 0.18 * np.tanh(standardized[:, 3])
        fy += 0.18 * np.sin(standardized[:, 0] * standardized[:, 1])
    del target, shift_size
    return fx, fy


def _signal(residual: np.ndarray, channel: str) -> np.ndarray:
    if channel == "linear":
        return residual
    if channel == "quadratic":
        return residual**2 - 1.0
    if channel == "tail":
        return np.sign(residual) * np.sqrt(np.abs(residual))
    if channel == "threshold":
        return (np.abs(residual) > 0.75).astype(np.float64) - 0.45
    raise ValueError(f"unknown channel: {channel}")


def _draw_xy(
    rng: np.random.Generator,
    z: np.ndarray,
    fx: np.ndarray,
    fy: np.ndarray,
    variable_mode: str,
    channel: str,
    alternative: bool,
    signal_strength: float,
) -> tuple[np.ndarray, np.ndarray]:
    ex = rng.normal(size=len(z))
    ey = rng.normal(size=len(z))
    twin = rng.normal(size=len(z))
    sx = 0.65 + 0.18 * np.minimum(np.abs(z[:, 0]), 2.5)
    sy = 0.70 + 0.16 * np.minimum(np.abs(z[:, 1]), 2.5)
    if variable_mode in {"binary_x", "mixed"}:
        probability_x = 1.0 / (1.0 + np.exp(-np.clip(fx, -5.0, 5.0)))
        x = rng.binomial(1, probability_x).astype(np.float64)
        twin_x = rng.binomial(1, probability_x).astype(np.float64)
        denom = np.sqrt(np.maximum(probability_x * (1.0 - probability_x), 0.04))
        residual_x = (x - probability_x) / denom
        twin_residual = (twin_x - probability_x) / denom
    else:
        x = fx + sx * ex
        residual_x = ex
        twin_residual = twin
    dependence = signal_strength * _signal(
        residual_x if alternative else twin_residual, channel
    )
    if variable_mode in {"binary_y", "mixed"}:
        logit = fy + dependence
        probability_y = 1.0 / (1.0 + np.exp(-np.clip(logit, -5.0, 5.0)))
        y = rng.binomial(1, probability_y).astype(np.float64)
    else:
        y = fy + sy * ey + dependence
    return x, y


def generate_pair(
    seed: int, spec: Stratum, *, strength_scale: float = 1.0
) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    d = _dimension(rng, spec.dimension)
    n_source = int(rng.integers(180, 281))
    n_target = int(rng.integers(180, 281))
    shift_size = {"mild": 0.20, "moderate": 0.40, "strong": 0.65}[spec.shift]
    active = min(d, 8 if spec.dimension == "high" else d)
    ax = np.zeros(d)
    ay = np.zeros(d)
    ax[:active] = rng.normal(scale=0.35, size=active)
    ay[:active] = rng.normal(scale=0.35, size=active)
    shift_direction = rng.normal(size=d)
    shift_direction /= max(float(np.linalg.norm(shift_direction)), 1e-12)
    source_z, z_types = _sample_z(
        rng, n_source, d, spec.z_family, False, spec.shift, shift_direction
    )
    target_z, _ = _sample_z(
        rng, n_target, d, spec.z_family, True, spec.shift, shift_direction
    )
    source_fx, source_fy = _nuisance(source_z, ax, ay, spec.route, False, shift_size)
    target_fx, target_fy = _nuisance(target_z, ax, ay, spec.route, True, shift_size)
    strength = float(rng.uniform(0.32, 0.52)) * float(strength_scale) * int(rng.choice((-1, 1)))
    source_state = rng.bit_generator.state
    null_source_x, null_source_y = _draw_xy(
        rng,
        source_z,
        source_fx,
        source_fy,
        spec.variable_mode,
        spec.channel,
        False,
        strength,
    )
    rng.bit_generator.state = source_state
    alt_source_x, alt_source_y = _draw_xy(
        rng,
        source_z,
        source_fx,
        source_fy,
        spec.variable_mode,
        spec.channel,
        True,
        strength,
    )
    state = rng.bit_generator.state
    null_x, null_y = _draw_xy(
        rng,
        target_z,
        target_fx,
        target_fy,
        spec.variable_mode,
        spec.channel,
        False,
        strength,
    )
    rng.bit_generator.state = state
    alt_x, alt_y = _draw_xy(
        rng,
        target_z,
        target_fx,
        target_fy,
        spec.variable_mode,
        spec.channel,
        True,
        strength,
    )
    x_type = "binary" if spec.variable_mode in {"binary_x", "mixed"} else "continuous"
    y_type = "binary" if spec.variable_mode in {"binary_y", "mixed"} else "continuous"
    common = {
        "alpha": 0.10,
        "feature_types": {"x": x_type, "y": y_type, "z": z_types},
        "generator_budget": 16_384,
        "declared_generator_route": "exact",
        "known_model_x": {"ax": ax.tolist(), "nonlinear": True},
        "shift_contract": {
            "kind": "identical_source_target_pz",
            "px_given_z_invariant": True,
            "density_ratio_lower": 1.0,
            "density_ratio_upper": 1.0,
        },
    }
    null = {
        **common,
        "source": {
            "x": null_source_x.tolist(),
            "y": null_source_y.tolist(),
            "z": source_z.tolist(),
        },
        "target": {"x": null_x.tolist(), "y": null_y.tolist(), "z": target_z.tolist()},
    }
    alternative = {
        **common,
        "source": {
            "x": alt_source_x.tolist(),
            "y": alt_source_y.tolist(),
            "z": source_z.tolist(),
        },
        "target": {"x": alt_x.tolist(), "y": alt_y.tolist(), "z": target_z.tolist()},
    }
    return null, alternative


def build_suite(seed: int, reps_per_stratum: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    records: list[dict] = []
    for stratum_index, spec in enumerate(STRATA):
        for pair_index in range(reps_per_stratum):
            strength_scale = (
                1.0 / 3.0 if (pair_index + stratum_index) % 2 == 1 else 1.0
            )
            null, alternative = generate_pair(
                int(rng.integers(0, 2**63 - 1)), spec, strength_scale=strength_scale
            )
            pair_key = f"{spec.name}:{pair_index}"
            for is_null, instance in ((1, null), (0, alternative)):
                records.append(
                    {
                        "instance": instance,
                        "truth": {
                            "stratum": spec.name,
                            "is_null": is_null,
                            "is_stress": 0,
                            "pair_key": pair_key,
                            "validity_groups": [
                                f"route:{spec.route}",
                                f"shift:{spec.shift}",
                                f"variables:{spec.variable_mode}",
                                f"z_family:{spec.z_family}",
                            ],
                        },
                        "candidate_seed": int(rng.integers(0, 2**31 - 1)),
                    }
                )
    rng.shuffle(records)
    return records
