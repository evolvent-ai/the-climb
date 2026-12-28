"""Disclosed rowwise DGPs for conditional independence under covariate shift.

Null and alternative datasets are independent. Within a dataset, source and
target use one structural equation; only the distribution of Z differs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

SCIENTIFIC_LEVEL = 3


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
        "elliptical_continuous_low_mild",
        "elliptical",
        "continuous",
        "generator_nonlinear",
        "low",
        "mild",
        "mixture",
        False,
    ),
    Stratum(
        "copula_continuous_medium_moderate",
        "copula",
        "continuous",
        "generator_nonlinear",
        "medium",
        "moderate",
        "mixture",
        False,
    ),
    Stratum(
        "manifold_continuous_medium_moderate",
        "manifold",
        "continuous",
        "generator_nonlinear",
        "medium",
        "moderate",
        "mixture",
        False,
    ),
    Stratum(
        "gaussian_continuous_high_strong",
        "gaussian",
        "continuous",
        "generator_nonlinear",
        "high",
        "strong",
        "mixture",
        False,
    ),
    Stratum(
        "elliptical_binary_x_medium_strong",
        "elliptical",
        "binary_x",
        "generator_nonlinear",
        "medium",
        "strong",
        "mixture",
        False,
    ),
    Stratum(
        "copula_binary_x_high_moderate",
        "copula",
        "binary_x",
        "generator_nonlinear",
        "high",
        "moderate",
        "mixture",
        False,
    ),
    Stratum(
        "manifold_binary_x_low_mild",
        "manifold",
        "binary_x",
        "generator_nonlinear",
        "low",
        "mild",
        "mixture",
        False,
    ),
    Stratum(
        "gaussian_binary_x_medium_strong",
        "gaussian",
        "binary_x",
        "generator_nonlinear",
        "medium",
        "strong",
        "mixture",
        False,
    ),
    Stratum(
        "elliptical_binary_y_high_moderate",
        "elliptical",
        "binary_y",
        "generator_nonlinear",
        "high",
        "moderate",
        "mixture",
        False,
    ),
    Stratum(
        "copula_binary_y_low_strong",
        "copula",
        "binary_y",
        "generator_nonlinear",
        "low",
        "strong",
        "mixture",
        False,
    ),
    Stratum(
        "manifold_binary_y_medium_mild",
        "manifold",
        "binary_y",
        "generator_nonlinear",
        "medium",
        "mild",
        "mixture",
        False,
    ),
    Stratum(
        "gaussian_binary_y_high_moderate",
        "gaussian",
        "binary_y",
        "generator_nonlinear",
        "high",
        "moderate",
        "mixture",
        False,
    ),
    Stratum(
        "elliptical_mixed_low_strong",
        "elliptical",
        "mixed",
        "generator_nonlinear",
        "low",
        "strong",
        "mixture",
        False,
    ),
    Stratum(
        "copula_mixed_medium_mild",
        "copula",
        "mixed",
        "generator_nonlinear",
        "medium",
        "mild",
        "mixture",
        False,
    ),
    Stratum(
        "manifold_mixed_high_moderate",
        "manifold",
        "mixed",
        "generator_nonlinear",
        "high",
        "moderate",
        "mixture",
        False,
    ),
    Stratum(
        "gaussian_mixed_medium_strong",
        "gaussian",
        "mixed",
        "generator_nonlinear",
        "medium",
        "strong",
        "mixture",
        False,
    ),
    Stratum(
        "elliptical_continuous_high_mild",
        "elliptical",
        "continuous",
        "generator_nonlinear",
        "high",
        "mild",
        "mixture",
        False,
    ),
    Stratum(
        "copula_continuous_low_strong",
        "copula",
        "continuous",
        "generator_nonlinear",
        "low",
        "strong",
        "mixture",
        False,
    ),
    Stratum(
        "manifold_continuous_high_moderate",
        "manifold",
        "continuous",
        "generator_nonlinear",
        "high",
        "moderate",
        "mixture",
        False,
    ),
    Stratum(
        "gaussian_continuous_low_mild",
        "gaussian",
        "continuous",
        "generator_nonlinear",
        "low",
        "mild",
        "mixture",
        False,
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
DECLARED_FORMAL_ROUTE = "generator_nonlinear"
REGIMES = tuple(spec.name for spec in STRATA)
FORMAL_STRATA = tuple(spec for spec in STRATA if not spec.stress)
STRESS_STRATA = tuple(spec for spec in STRATA if spec.stress)
FINAL_NULL_REPS_PER_STRATUM = 1000
FINAL_ALT_REPS_PER_STRATUM = 256
FINAL_STRESS_REPS_PER_STRATUM = 32
FINAL_PANEL_BLOCKS = 5
FINAL_NULL_REPS_PER_BLOCK = (200, 200, 200, 200, 200)
FINAL_ALT_REPS_PER_BLOCK = (52, 51, 51, 51, 51)
FINAL_STRESS_REPS_PER_BLOCK = (7, 7, 6, 6, 6)
OVERLAP_TILT = {"mild": 0.20, "moderate": 0.38, "strong": 0.55}
OVERLAP_DENSITY_RATIO_MIN = 1.0 - max(OVERLAP_TILT.values())
OVERLAP_DENSITY_RATIO_MAX = 1.0 + max(OVERLAP_TILT.values())
THRESHOLD_SIGNAL_MULTIPLIER = 1.50
ALTERNATIVE_CHANNELS = ("linear", "quadratic", "tail", "threshold")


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
            proposals = _base_z(rng, max(64, 2 * (n - count)), d, family, copula_rho)
            probability = (1.0 + delta * np.tanh(proposals @ direction)) / (1.0 + delta)
            retained = proposals[rng.random(len(proposals)) < probability]
            accepted.append(retained)
            count += len(retained)
        z = np.vstack(accepted)[:n]
    z_types = ["continuous"] * d
    if d >= 4:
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
        fy += 0.40 * (standardized[:, 0] > 0.0)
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
        return (np.abs(residual) > 0.75).astype(np.float64) - math.erfc(
            0.75 / math.sqrt(2.0)
        )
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
    sx = 0.65 + 0.18 * np.minimum(np.abs(z[:, 0]), 2.5)
    sy = 0.70 + 0.16 * np.minimum(np.abs(z[:, 1]), 2.5)
    if variable_mode in {"binary_x", "mixed"}:
        probability_x = 1.0 / (1.0 + np.exp(-np.clip(fx, -5.0, 5.0)))
        scale = np.sqrt(np.maximum(probability_x * (1.0 - probability_x), 0.04))
        x = rng.binomial(1, probability_x).astype(np.float64)
        residual_x = (x - probability_x) / scale
        x_twin = rng.binomial(1, probability_x).astype(np.float64)
        twin = (x_twin - probability_x) / scale
        signal = _signal(residual_x if alternative else twin, channel)
        # Center with the population conditional mean, never a sample mean.
        signal -= (1.0 - probability_x) * _signal(
            -probability_x / scale, channel
        ) + probability_x * _signal((1.0 - probability_x) / scale, channel)
    else:
        x = fx + sx * ex
        twin = rng.normal(size=len(z))
        signal = _signal(ex if alternative else twin, channel)
    dependence = signal_strength * signal
    if variable_mode in {"binary_y", "mixed"}:
        logit = fy + dependence
        probability_y = 1.0 / (1.0 + np.exp(-np.clip(logit, -5.0, 5.0)))
        y = rng.binomial(1, probability_y).astype(np.float64)
    else:
        y = fy + sy * ey + dependence
    return x, y


def generate_instance(seed: int, spec: Stratum, alternative: bool) -> dict:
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
    channel = (
        str(rng.choice(ALTERNATIVE_CHANNELS))
        if spec.channel == "mixture"
        else spec.channel
    )
    strength = float(rng.uniform(0.32, 0.52)) * int(rng.choice((-1, 1)))
    # Prespecified signal scaling, shared across domains and hypotheses.
    if channel == "threshold":
        strength *= THRESHOLD_SIGNAL_MULTIPLIER
    source_x, source_y = _draw_xy(
        rng,
        source_z,
        source_fx,
        source_fy,
        spec.variable_mode,
        channel,
        alternative,
        strength,
    )
    target_x, target_y = _draw_xy(
        rng,
        target_z,
        target_fx,
        target_fy,
        spec.variable_mode,
        channel,
        alternative,
        strength,
    )
    x_type = "binary" if spec.variable_mode in {"binary_x", "mixed"} else "continuous"
    y_type = "binary" if spec.variable_mode in {"binary_y", "mixed"} else "continuous"
    common = {
        "source": {
            "x": source_x.tolist(),
            "y": source_y.tolist(),
            "z": source_z.tolist(),
        },
        "alpha": 0.10,
        "feature_types": {"x": x_type, "y": y_type, "z": z_types},
        "generator_budget": 16_384,
        "declared_generator_route": "nonlinear",
        "shift_contract": {
            "kind": "bounded_tilt_of_p_z_only",
            "px_given_z_invariant": True,
            "py_given_xz_invariant": True,
            "density_ratio_lower": 1.0 - OVERLAP_TILT[spec.shift],
            "density_ratio_upper": 1.0 + OVERLAP_TILT[spec.shift],
        },
    }
    return {
        **common,
        "target": {
            "x": target_x.tolist(),
            "y": target_y.tolist(),
            "z": target_z.tolist(),
        },
    }


def generate_pair(seed: int, spec: Stratum) -> tuple[dict, dict]:
    """Generate two independent datasets; pairing refers only to allocation."""
    seeds = np.random.SeedSequence(seed).generate_state(2, dtype=np.uint64)
    return (
        generate_instance(int(seeds[0]), spec, False),
        generate_instance(int(seeds[1]), spec, True),
    )


def validity_groups(spec: Stratum) -> tuple[str, ...]:
    return (
        f"variables:{spec.variable_mode}",
        f"shift:{spec.shift}",
        f"z_family:{spec.z_family}",
        f"dimension:{spec.dimension}",
        f"family:{spec.name}",
    )


def build_suite(
    seed: int,
    null_reps_per_stratum: int,
    alt_reps_per_stratum: int | None = None,
    stress_reps_per_stratum: int = 0,
    *,
    pair_namespace: str = "",
    strata: tuple[Stratum, ...] = STRATA,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    records: list[dict] = []
    alt_reps = (
        null_reps_per_stratum if alt_reps_per_stratum is None else alt_reps_per_stratum
    )
    selected = [
        *[
            (spec, null_reps_per_stratum, alt_reps)
            for spec in strata
            if not spec.stress
        ],
        *[
            (spec, stress_reps_per_stratum, stress_reps_per_stratum)
            for spec in strata
            if spec.stress and stress_reps_per_stratum > 0
        ],
    ]
    for spec, null_reps, alternative_reps in selected:
        for pair_index in range(max(null_reps, alternative_reps)):
            null, alternative = generate_pair(int(rng.integers(0, 2**63 - 1)), spec)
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
                            "validity_groups": list(validity_groups(spec)),
                        },
                        "candidate_seed": int(rng.integers(0, 2**31 - 1)),
                    }
                )
    rng.shuffle(records)
    return records


def final_batches(block_seeds: tuple[int, ...], ordering_seed: int):
    """Yield the complete panel with bounded memory and independent family streams.

    Each case has an independent candidate seed and a fresh candidate process.
    Batch boundaries affect transport only; loop-test, calibration, and final
    evaluation consume this same iterator and all its records.
    """
    if len(block_seeds) != FINAL_PANEL_BLOCKS:
        raise ValueError(f"final panel requires {FINAL_PANEL_BLOCKS} block seeds")
    for block, seed in enumerate(block_seeds):
        order = np.random.default_rng(int(ordering_seed) + block).permutation(
            len(STRATA)
        )
        for family in order:
            family_seed = int(
                np.random.SeedSequence(
                    [int(seed), int(family), 0xC17C0DE]
                ).generate_state(1, dtype=np.uint64)[0]
            )
            records = build_suite(
                family_seed,
                FINAL_NULL_REPS_PER_BLOCK[block],
                FINAL_ALT_REPS_PER_BLOCK[block],
                FINAL_STRESS_REPS_PER_BLOCK[block],
                pair_namespace=f"b{block}:",
                strata=(STRATA[int(family)],),
            )
            for start in range(0, len(records), 256):
                yield records[start : start + 256]


def final_suite(block_seeds: tuple[int, ...], ordering_seed: int) -> list[dict]:
    """Materialize a panel for bounded developer checks; production streams it."""
    return [
        record
        for batch in final_batches(block_seeds, ordering_seed)
        for record in batch
    ]
