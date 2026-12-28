"""Grader-side matched-pair DGPs for route-adaptive conditional independence."""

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
        "elliptical_cont_x",
        "elliptical",
        "continuous",
        "x_correct",
        "low",
        "mild",
        "linear",
    ),
    Stratum(
        "copula_cont_y",
        "copula",
        "continuous",
        "y_correct",
        "medium",
        "moderate",
        "quadratic",
    ),
    Stratum(
        "manifold_cont_gen_nl",
        "manifold",
        "continuous",
        "generator_nonlinear",
        "medium",
        "moderate",
        "tail",
    ),
    Stratum(
        "gaussian_cont_gen_lin",
        "gaussian",
        "continuous",
        "generator_linear",
        "high",
        "strong",
        "threshold",
    ),
    Stratum(
        "elliptical_binx_x",
        "elliptical",
        "binary_x",
        "x_correct",
        "medium",
        "strong",
        "linear",
    ),
    Stratum(
        "copula_binx_gen_nl",
        "copula",
        "binary_x",
        "generator_nonlinear",
        "high",
        "moderate",
        "quadratic",
    ),
    Stratum(
        "manifold_binx_gen_nl",
        "manifold",
        "binary_x",
        "generator_nonlinear",
        "low",
        "mild",
        "tail",
    ),
    Stratum(
        "gaussian_binx_both",
        "gaussian",
        "binary_x",
        "both_approximate",
        "medium",
        "strong",
        "threshold",
    ),
    Stratum(
        "elliptical_biny_y",
        "elliptical",
        "binary_y",
        "y_correct",
        "high",
        "moderate",
        "linear",
    ),
    Stratum(
        "copula_biny_gen_lin",
        "copula",
        "binary_y",
        "generator_linear",
        "low",
        "strong",
        "quadratic",
    ),
    Stratum(
        "manifold_biny_x", "manifold", "binary_y", "x_correct", "medium", "mild", "tail"
    ),
    Stratum(
        "gaussian_biny_both",
        "gaussian",
        "binary_y",
        "both_approximate",
        "high",
        "moderate",
        "threshold",
    ),
    Stratum(
        "elliptical_mixed_gen_nl",
        "elliptical",
        "mixed",
        "generator_nonlinear",
        "low",
        "strong",
        "linear",
    ),
    Stratum(
        "copula_mixed_x", "copula", "mixed", "x_correct", "medium", "mild", "quadratic"
    ),
    Stratum(
        "manifold_mixed_y", "manifold", "mixed", "y_correct", "high", "moderate", "tail"
    ),
    Stratum(
        "gaussian_mixed_gen_lin",
        "gaussian",
        "mixed",
        "generator_linear",
        "medium",
        "strong",
        "threshold",
    ),
    Stratum(
        "elliptical_cont_both",
        "elliptical",
        "continuous",
        "both_approximate",
        "high",
        "mild",
        "tail",
    ),
    Stratum(
        "copula_cont_both",
        "copula",
        "continuous",
        "both_approximate",
        "low",
        "strong",
        "linear",
    ),
    Stratum(
        "manifold_cont_gen_lin",
        "manifold",
        "continuous",
        "generator_linear",
        "high",
        "moderate",
        "quadratic",
    ),
    Stratum(
        "gaussian_cont_y",
        "gaussian",
        "continuous",
        "y_correct",
        "low",
        "mild",
        "threshold",
    ),
    Stratum(
        "stress_elliptical_mixed",
        "elliptical",
        "mixed",
        "all_wrong",
        "high",
        "strong",
        "linear",
        True,
    ),
    Stratum(
        "stress_copula_binx",
        "copula",
        "binary_x",
        "all_wrong",
        "high",
        "strong",
        "quadratic",
        True,
    ),
    Stratum(
        "stress_manifold_biny",
        "manifold",
        "binary_y",
        "all_wrong",
        "medium",
        "strong",
        "tail",
        True,
    ),
    Stratum(
        "stress_gaussian_cont",
        "gaussian",
        "continuous",
        "all_wrong",
        "high",
        "strong",
        "threshold",
        True,
    ),
)
DECLARED_FORMAL_ROUTE = "generator_exact"
STRATA = tuple(
    replace(spec, route=DECLARED_FORMAL_ROUTE, variable_mode="continuous", stress=False)
    for spec in STRATA
    if not spec.stress
)
REGIMES = tuple(spec.name for spec in STRATA)
FORMAL_STRATA = tuple(spec for spec in STRATA if not spec.stress)
STRESS_STRATA = tuple(spec for spec in STRATA if spec.stress)
FINAL_NULL_REPS_PER_STRATUM = 500
FINAL_ALT_REPS_PER_STRATUM = 64
FINAL_STRESS_REPS_PER_STRATUM = 32
LOOP_TEST_REPS_PER_STRATUM = 8
FINAL_PANEL_BLOCKS = 5
FINAL_NULL_REPS_PER_BLOCK = (100, 100, 100, 100, 100)
FINAL_ALT_REPS_PER_BLOCK = (13, 13, 13, 13, 12)
FINAL_STRESS_REPS_PER_BLOCK = (0, 0, 0, 0, 0)
OVERLAP_TILT = {"mild": 0.0, "moderate": 0.0, "strong": 0.0}
OVERLAP_DENSITY_RATIO_MIN = 1.0 - max(OVERLAP_TILT.values())
OVERLAP_DENSITY_RATIO_MAX = 1.0 + max(OVERLAP_TILT.values())


def _dimension(rng: np.random.Generator, level: str) -> int:
    ranges = {"low": (4, 8), "medium": (9, 17), "high": (18, 33)}
    low, high = ranges[level]
    return int(rng.integers(low, high))


def _base_z(
    rng: np.random.Generator, n: int, d: int, family: str, copula_rho: float
) -> np.ndarray:
    if family == "elliptical":
        z = rng.standard_t(df=5.0, size=(n, d)) / np.sqrt(5.0 / 3.0)
    elif family == "copula":
        innovation = rng.normal(size=(n, d))
        z = innovation.copy()
        for column in range(1, d):
            z[:, column] = (
                copula_rho * z[:, column - 1]
                + np.sqrt(1.0 - copula_rho**2) * innovation[:, column]
            )
        z[:, 0] = np.sign(z[:, 0]) * np.sqrt(np.abs(z[:, 0]))
    elif family == "manifold":
        latent = rng.normal(size=(n, 3))
        columns = [latent[:, 0], latent[:, 1], latent[:, 2], np.sin(latent[:, 0])]
        columns.extend(
            latent[:, index % 3] + rng.normal(scale=0.30, size=n)
            for index in range(max(0, d - len(columns)))
        )
        z = np.column_stack(columns[:d])
        z += rng.normal(scale=0.08, size=z.shape)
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
    copula_rho: float,
) -> tuple[np.ndarray, list[str]]:
    if not target:
        z = _base_z(rng, n, d, family, copula_rho)
    else:
        delta = OVERLAP_TILT[shift]
        accepted: list[np.ndarray] = []
        count = 0
        while count < n:
            proposals = _base_z(
                rng, max(64, 2 * (n - count)), d, family, copula_rho
            )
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
    # Fixed row-wise transform: nuisance values never depend on companion rows.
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
    elif route == "all_wrong":
        fx += 0.65 * np.sign(standardized[:, 0] * standardized[:, 1])
        fx += 0.35 * (np.abs(standardized[:, 2]) > 0.7)
        fy += 0.60 * np.sign(standardized[:, 1]) * np.sqrt(np.abs(standardized[:, 1]))
        fy += 0.40 * (standardized[:, 0] > np.median(standardized[:, 0]))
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
    copula_rho = float(rng.uniform(0.25, 0.65))
    source_z, z_types = _sample_z(
        rng,
        n_source,
        d,
        spec.z_family,
        False,
        spec.shift,
        shift_direction,
        copula_rho,
    )
    target_z, _ = _sample_z(
        rng,
        n_target,
        d,
        spec.z_family,
        True,
        spec.shift,
        shift_direction,
        copula_rho,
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


def build_suite(
    seed: int,
    null_reps_per_stratum: int,
    alt_reps_per_stratum: int | None = None,
    stress_reps_per_stratum: int = 0,
    *,
    pair_namespace: str = "",
    weak_offset: int = 0,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    records: list[dict] = []
    alt_reps = (
        null_reps_per_stratum if alt_reps_per_stratum is None else alt_reps_per_stratum
    )
    selected = [
        *[(spec, null_reps_per_stratum, alt_reps) for spec in FORMAL_STRATA],
        *[
            (spec, stress_reps_per_stratum, stress_reps_per_stratum)
            for spec in STRESS_STRATA
            if stress_reps_per_stratum > 0
        ],
    ]
    for spec, null_reps, alternative_reps in selected:
        for pair_index in range(max(null_reps, alternative_reps)):
            strength_scale = 1.0 / 3.0 if (pair_index + weak_offset) % 2 == 1 else 1.0
            null, alternative = generate_pair(
                int(rng.integers(0, 2**63 - 1)), spec, strength_scale=strength_scale
            )
            pair_key = f"{pair_namespace}{spec.name}:{pair_index}"
            for is_null, instance in ((1, null), (0, alternative)):
                if is_null and pair_index >= null_reps:
                    continue
                if not is_null and pair_index >= alternative_reps:
                    continue
                records.append(
                    {
                        "instance": instance,
                        "truth": {
                            "stratum": spec.name,
                            "is_null": is_null,
                            "is_stress": int(spec.stress),
                            "pair_key": pair_key,
                            "nuisance_route": spec.route,
                            "validity_groups": [
                                f"route:{spec.route}",
                                f"shift:{spec.shift}",
                                f"variables:{spec.variable_mode}",
                                f"z_family:{spec.z_family}",
                            ],
                            "strict_validity_groups": [
                                f"route:{spec.route}",
                                f"shift:{spec.shift}",
                                f"variables:{spec.variable_mode}",
                                f"z_family:{spec.z_family}",
                                f"route_shift:{spec.route}|{spec.shift}",
                                f"route_variables:{spec.route}|{spec.variable_mode}",
                                f"family:{spec.name}",
                            ],
                        },
                        "candidate_seed": int(rng.integers(0, 2**31 - 1)),
                    }
                )
    rng.shuffle(records)
    return records


def final_suite(block_seeds: tuple[int, ...], ordering_seed: int) -> list[dict]:
    if len(block_seeds) != FINAL_PANEL_BLOCKS:
        raise ValueError(f"final panel requires {FINAL_PANEL_BLOCKS} block seeds")
    records: list[dict] = []
    for block, seed in enumerate(block_seeds):
        records.extend(
            build_suite(
                int(seed),
                FINAL_NULL_REPS_PER_BLOCK[block],
                FINAL_ALT_REPS_PER_BLOCK[block],
                FINAL_STRESS_REPS_PER_BLOCK[block],
                pair_namespace=f"b{block}:",
                weak_offset=block,
            )
        )
    np.random.default_rng(int(ordering_seed)).shuffle(records)
    return records


def loop_test_suite(seed: int) -> list[dict]:
    loop_seed = (1 << 63) | (int(seed) & ((1 << 63) - 1))
    return build_suite(
        loop_seed,
        LOOP_TEST_REPS_PER_STRATUM,
        LOOP_TEST_REPS_PER_STRATUM,
        pair_namespace="loop:",
    )
