"""Full research panel: heavy-tailed MAR regression and paper covariance controls.

Production requires independently calibrated reference widths. See ../CASE_DESIGN.md.
"""

from __future__ import annotations
import hashlib
import hmac
import json
import math
import os
from collections.abc import Iterator
from pathlib import Path
import numpy as np

PANEL_VERSION = "frontierstats-hdci-research-heavy-mar-v4"
SCIENTIFIC_LEVEL = 3
REFERENCE_WIDTH_SOURCE = "analytic_review_proxy_v3"
REFERENCE_WIDTH_METHOD_VERSION = "not_frozen_review_only"
STRATA = (
    "ma_two_lag",
    "circulant_band",
    "block_equi",
    "sparse_cholesky",
    "sign_switching_chain",
    "random_band_rotation",
    "toeplitz_high_correlation",
    "equicorrelated_high_correlation",
)
SCALES = ("small", "medium", "large")
SIGNAL_BANDS = ("below", "boundary", "above")
TAIL_CLASSES = (
    "student_t_df_5_5",
    "student_t_df_7",
    "symmetric_pareto_shape_5_5",
    "skew_t_df_5_5",
)
VARIANT_MODES = TAIL_CLASSES
VARIANTS_PER_STRATUM = len(VARIANT_MODES)
FAMILY_DEFINITIONS = tuple(
    {"family_id": f"{s}:{m}", "stratum": s, "variant": v, "tail_class": m}
    for s in STRATA
    for v, m in enumerate(VARIANT_MODES)
)
HIDDEN_FAMILY_COUNT = len(FAMILY_DEFINITIONS)
FAMILY_DEFINITION_SHA256 = hashlib.sha256(
    json.dumps(FAMILY_DEFINITIONS, sort_keys=True, separators=(",", ":")).encode()
).hexdigest()
TARGET_COUNT = 6
CONTRAST_SUPPORT_MAX = 3
MODEL_FAMILIES = ("linear",)
DEPENDENCE_KINDS = ("iid",)
N_RANGE = (100, 192)
P_RANGE = (256, 500)
SPARSITY_RANGE = (3, 15)
MAR_PROPENSITY_FLOOR = 0.35
FINITE_MOMENT_ORDER = 4.25
SCREEN_REPS_PER_STRATUM = 288
FINAL_REPS_PER_STRATUM = 1440
REFERENCE_REPS_PER_STRATUM = 5760
LOOP_TEST_REPS_PER_STRATUM = FINAL_REPS_PER_STRATUM
LOOP_TEST_STRATA = STRATA
STABILITY_DATASETS_PER_STRATUM = 4
STABILITY_SEEDS_PER_DATASET = 3
_SCALE_SPEC = {
    "small": ((176, 193), (256, 321), (8, 10)),
    "medium": ((152, 177), (320, 401), (9, 11)),
    "large": ((128, 153), (400, 481), (10, 13)),
}


def validate_reference_generator_sha256(
    recorded: str, *, expected_source: Path | None = None
) -> None:
    """Bind the installed namespace adaptation to its original width calibration."""
    source = Path(__file__).resolve()
    if expected_source is not None and source != expected_source.resolve():
        raise RuntimeError("loaded generator differs from the configured private source")
    actual = hashlib.sha256(source.read_bytes()).hexdigest()
    if recorded == actual:
        return
    binding_path = source.parent / "reference_generator_installation.json"
    if not binding_path.is_file():
        binding_path = source.parent / "private/reference_generator_installation.json"
    binding = json.loads(binding_path.read_bytes())
    if (
        not isinstance(binding, dict)
        or set(binding) != {"schema_version", "installed_source_sha256", "calibration_source_sha256"}
        or binding["schema_version"] != 1
        or binding["installed_source_sha256"] != actual
        or binding["calibration_source_sha256"]
        != "4ef547a56cd6e379058a02e8db22954df2728a592d9a78bf7acde63ce95cd640"
        or recorded != binding["calibration_source_sha256"]
    ):
        raise RuntimeError("installed generator differs from its calibrated source binding")


def _load_reference_widths():
    if os.environ.get("TASK_REFERENCE_WIDTH_CALIBRATION_MODE") == "1":
        return {}
    configured = os.environ.get("TASK_REFERENCE_WIDTHS_PATH")
    path = (
        Path(configured)
        if configured
        else Path(__file__).with_name("reference_widths_v4.json")
    )
    if not path.is_file():
        return {}
    expected = os.environ.get("TASK_REFERENCE_WIDTHS_SHA256", "").strip()
    sha_file = path.with_suffix(path.suffix + ".sha256")
    if not expected and sha_file.is_file():
        expected = sha_file.read_text(encoding="ascii").strip()
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if len(expected) != 64 or not hmac.compare_digest(actual, expected):
        raise RuntimeError("frozen reference-width sidecar revision mismatch")
    payload = json.loads(path.read_text(encoding="utf-8"))
    validate_reference_generator_sha256(payload.get("generator_sha256"))
    if (
        payload.get("panel_version") != PANEL_VERSION
        or payload.get("status") != "frozen"
        or payload.get("method") != "debiased-lasso-bonferroni-v3"
        or int(payload.get("reps_per_stratum", 0)) != REFERENCE_REPS_PER_STRATUM
    ):
        raise RuntimeError("frozen reference-width sidecar manifest mismatch")
    widths = payload.get("widths")
    expected_keys = {
        f"{definition['family_id']}|{scale}|{signal_band}"
        for definition in FAMILY_DEFINITIONS
        for scale in SCALES
        for signal_band in SIGNAL_BANDS
    }
    if not isinstance(widths, dict) or set(widths) != expected_keys:
        raise RuntimeError("frozen reference-width table is incomplete")
    if any(
        not isinstance(value, list)
        or len(value) != TARGET_COUNT
        or any(
            not isinstance(item, (int, float))
            or not math.isfinite(float(item))
            or float(item) <= 0.0
            for item in value
        )
        for value in widths.values()
    ):
        raise RuntimeError("frozen reference-width table is malformed")
    return widths


_FROZEN_REFERENCE_WIDTHS = _load_reference_widths()
if _FROZEN_REFERENCE_WIDTHS:
    REFERENCE_WIDTH_SOURCE = "frozen_reference_method"
    REFERENCE_WIDTH_METHOD_VERSION = "debiased-lasso-bonferroni-v3"


def _case_seed(root: int, family: str | int, rep: int, purpose: str) -> int:
    payload = f"{PANEL_VERSION}:{root:064x}:{purpose}:{family}:{rep}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63)


def _unit_t(rng, df, shape):
    return rng.standard_t(df, size=shape) / math.sqrt(df / (df - 2.0))


def _pareto(rng, shape, size):
    magnitude = (rng.pareto(shape, size=size) + 1.0) * math.sqrt((shape - 2.0) / shape)
    return rng.choice((-1.0, 1.0), size=size) * magnitude


def _skew_t(rng, df, size):
    raw = _unit_t(rng, df, size)
    expected = (
        (2.0 * math.sqrt(df) * math.gamma((df + 1.0) / 2.0))
        / ((df - 1.0) * math.sqrt(math.pi) * math.gamma(df / 2.0))
        / math.sqrt(df / (df - 2.0))
    )
    return (raw + 0.20 * (np.abs(raw) - expected)) / 1.025


def _innovations(rng, n, p, variant):
    if variant == 0:
        return _unit_t(rng, 5.5, (n, p))
    if variant == 1:
        return _unit_t(rng, 7.0, (n, p))
    if variant == 2:
        return _pareto(rng, 5.5, (n, p))
    return _skew_t(rng, 5.5, (n, p))


def _design(rng, n, p, stratum, variant):
    e = _innovations(rng, n, p, variant)
    strength = (0.88, 0.96, 1.04, 1.10)[variant]
    # Covariance controls from van de Geer et al. (2014), adapted to the
    # task's finite-moment innovations and entrywise MAR observation model.
    if stratum == "toeplitz_high_correlation":
        x = e.copy()
        for j in range(1, p):
            x[:, j] = 0.9 * x[:, j - 1] + math.sqrt(1.0 - 0.9**2) * e[:, j]
        return x
    if stratum == "equicorrelated_high_correlation":
        return math.sqrt(0.2) * e + math.sqrt(0.8) * _innovations(rng, n, 1, variant)
    if stratum == "ma_two_lag":
        return (
            e + 0.30 * strength * np.roll(e, 1, axis=1) - 0.14 * np.roll(e, 2, axis=1)
        ) / math.sqrt(1.0 + (0.30 * strength) ** 2 + 0.14**2)
    if stratum == "circulant_band":
        return (
            e + 0.24 * strength * np.roll(e, 1, axis=1) + 0.18 * np.roll(e, -2, axis=1)
        ) / math.sqrt(1.0 + (0.24 * strength) ** 2 + 0.18**2)
    if stratum == "block_equi":
        x = e.copy()
        for start in range(0, p, 11):
            stop = min(start + 11, p)
            shock = _innovations(rng, n, 1, variant)
            x[:, start:stop] = (x[:, start:stop] + 0.34 * strength * shock) / math.sqrt(
                1.0 + (0.34 * strength) ** 2
            )
        return x
    if stratum == "sparse_cholesky":
        x = e.copy()
        for j in range(3, p):
            x[:, j] = (
                e[:, j] + 0.28 * strength * x[:, j - 1] - 0.12 * x[:, j - 3]
            ) / math.sqrt(1.0 + (0.28 * strength) ** 2 + 0.12**2)
        return x
    if stratum == "sign_switching_chain":
        x = e.copy()
        for j in range(1, p):
            coefficient = 0.38 * strength * (-1.0 if j % 4 == 0 else 1.0)
            x[:, j] = (e[:, j] + coefficient * x[:, j - 1]) / math.sqrt(
                1.0 + coefficient**2
            )
        return x
    angles = rng.uniform(-0.32, 0.32, p - 1)
    x = e.copy()
    for j, angle in enumerate(angles, start=1):
        x[:, j] = math.cos(angle) * e[:, j] + math.sin(angle) * e[:, j - 1]
    return x


def _missing(rng, complete, stratum, variant):
    a = np.clip(complete[:, :3], -2.4, 2.4)
    score = (
        (0.36 + 0.025 * variant) * a[:, 0]
        - 0.29 * a[:, 1]
        + 0.15 * a[:, 2]
        + 0.10 * np.sin(a[:, 0] * a[:, 2])
    )
    if stratum in ("circulant_band", "sign_switching_chain"):
        score += 0.09 * np.tanh(a[:, 1] ** 2 - 1.0)
    intercept = rng.uniform(-0.55, 0.50, complete.shape[1])
    logistic = 1.0 / (1.0 + np.exp(-(score[:, None] + intercept[None, :])))
    propensity = MAR_PROPENSITY_FLOOR + 0.60 * logistic
    propensity[:, :3] = 1.0
    observed = rng.random(complete.shape) < propensity
    return np.where(observed, complete, 0.0), observed, float(propensity.min())


def _noise(rng, n, variant):
    if variant == 0:
        return _unit_t(rng, 5.5, (n,))
    if variant == 1:
        return _unit_t(rng, 7.0, (n,))
    if variant == 2:
        return _pareto(rng, 5.5, (n,))
    return _skew_t(rng, 5.5, (n,))


def generate_case(
    seed: int,
    stratum: str,
    scale: str | None = None,
    variant: int = 0,
    signal_band: str = "boundary",
):
    if stratum not in STRATA or not 0 <= variant < VARIANTS_PER_STRATUM:
        raise ValueError("unknown hidden family")
    rng = np.random.default_rng(seed)
    scale = scale or SCALES[int(rng.integers(0, 3))]
    if scale not in _SCALE_SPEC or signal_band not in SIGNAL_BANDS:
        raise ValueError("unknown scale or signal band")
    (nl, nh), (pl, ph), (sl, sh) = _SCALE_SPEC[scale]
    n, p, s = (
        int(rng.integers(nl, nh)),
        int(rng.integers(pl, ph)),
        int(rng.integers(sl, sh)),
    )
    if stratum in ("toeplitz_high_correlation", "equicorrelated_high_correlation"):
        n, p, s = 100, 500, {"small": 3, "medium": 8, "large": 15}[scale]
    complete = _design(rng, n, p, stratum, variant)
    # Targets are declared before support assignment. Their visible locations
    # do not reveal which effects are zero. Each draw randomly assigns one
    # strong and one local effect to two of the six target rows; four are null.
    targets = rng.choice(np.arange(3, p), size=8, replace=False)
    contrasts = [{"indices": [int(targets[j])], "weights": [1.0]} for j in range(4)]
    contrasts.extend(
        [
            {"indices": [int(targets[4]), int(targets[5])], "weights": [1.0, -0.5]},
            {"indices": [int(targets[6]), int(targets[7])], "weights": [1.0, 0.5]},
        ]
    )
    matrix = np.zeros((TARGET_COUNT, p))
    for row, contrast in enumerate(contrasts):
        matrix[row, contrast["indices"]] = contrast["weights"]
    strong_row, local_row = map(int, rng.choice(TARGET_COUNT, size=2, replace=False))
    beta = np.zeros(p)
    strong_position = int(rng.integers(len(contrasts[strong_row]["indices"])))
    local_position = int(rng.integers(len(contrasts[local_row]["indices"])))
    strong_index = contrasts[strong_row]["indices"][strong_position]
    local_index = contrasts[local_row]["indices"][local_position]
    beta[strong_index] = (
        rng.choice((-1.0, 1.0))
        * rng.uniform(0.23, 0.41)
        / contrasts[strong_row]["weights"][strong_position]
    )
    amp = {"below": 0.72, "boundary": 1.0, "above": 1.38}[signal_band] * math.sqrt(
        math.log(p) / n
    )
    beta[local_index] = (
        rng.choice((-1.0, 1.0)) * amp / contrasts[local_row]["weights"][local_position]
    )
    pool = np.setdiff1d(np.arange(3, p), targets)
    nuisance = rng.choice(pool, size=s - 2, replace=False)
    beta[nuisance] = rng.choice((-1.0, 1.0), s - 2) * rng.uniform(0.18, 0.35, s - 2)
    assert np.count_nonzero(beta) == s
    local_alternative = [row == local_row for row in range(TARGET_COUNT)]
    sigma = float(rng.uniform(0.80, 1.16))
    y = np.einsum("ij,j->i", complete, beta, optimize=False) + sigma * _noise(
        rng, n, variant
    )
    x, observed, floor = _missing(rng, complete, stratum, variant)
    miss = 1.0 - float(observed.mean())
    widths = (
        2.0
        * 3.24
        * sigma
        * (1.0 + 1.05 * miss)
        * np.sqrt(np.sum(matrix**2, axis=1))
        / math.sqrt(n)
    )
    widths = np.asarray(
        _FROZEN_REFERENCE_WIDTHS.get(
            f"{stratum}:{VARIANT_MODES[variant]}|{scale}|{signal_band}", widths
        ),
        dtype=float,
    )
    instance = {
        "x": x.tolist(),
        "observed": observed.astype(int).tolist(),
        "y": y.tolist(),
        "model_family": "linear",
        "contrasts": contrasts,
        "dependence": {"kind": "iid", "groups": list(range(n))},
        "alpha": 0.05,
    }
    truth = {
        "stratum": stratum,
        "family_id": f"{stratum}:{VARIANT_MODES[variant]}",
        "scale": scale,
        "signal_band": signal_band,
        "model_family": "linear",
        "factor_count": 0,
        "sparsity": s,
        "target_active_positions": [
            strong_position
            if row == strong_row
            else local_position
            if row == local_row
            else None
            for row in range(TARGET_COUNT)
        ],
        "propensity_floor": floor,
        "finite_moment_order": FINITE_MOMENT_ORDER,
        "tail_class": VARIANT_MODES[variant],
        "structural_variant": VARIANT_MODES[variant],
        "target_values": (np.einsum("ij,j->i", matrix, beta, optimize=False)).tolist(),
        "reference_width": widths.tolist(),
        "local_alternative": local_alternative,
        "target_roles": [
            "local" if row == local_row else "strong" if row == strong_row else "null"
            for row in range(TARGET_COUNT)
        ],
        "stability_only": False,
    }
    return instance, truth


def iter_suite(
    root_seed: int,
    reps_per_stratum: int,
    strata: tuple[str, ...] = STRATA,
    *,
    start: int = 0,
    purpose: str = "final",
) -> Iterator[dict]:
    if root_seed < 0 or reps_per_stratum < 1 or start < 0 or not strata:
        raise ValueError("invalid suite arguments")
    descriptors = [
        (family, rep)
        for family in strata
        for rep in range(start, start + reps_per_stratum)
    ]
    order = np.random.default_rng(_case_seed(root_seed, "order", start, purpose))
    order.shuffle(descriptors)
    for family, rep in descriptors:
        scale = SCALES[rep % 3]
        variant = rep % VARIANTS_PER_STRATUM
        band = SIGNAL_BANDS[(rep // (3 * VARIANTS_PER_STRATUM)) % 3]
        seed = _case_seed(root_seed, family, rep, purpose)
        instance, truth = generate_case(seed, family, scale, variant, band)
        truth["dataset_id"] = f"{family}:{scale}:{rep}"
        yield {
            "instance": instance,
            "truth": truth,
            "candidate_seed": _case_seed(root_seed, family, rep, "candidate") % (2**31),
        }


def screen_suite(root_seed: int):
    return iter_suite(root_seed, SCREEN_REPS_PER_STRATUM, purpose="final")


def confirm_suite(root_seed: int):
    return iter_suite(
        root_seed,
        FINAL_REPS_PER_STRATUM - SCREEN_REPS_PER_STRATUM,
        start=SCREEN_REPS_PER_STRATUM,
        purpose="final",
    )


def final_suite(root_seed: int):
    return iter_suite(root_seed, FINAL_REPS_PER_STRATUM, purpose="final")


def loop_test_suite(root_seed: int):
    return final_suite(root_seed)


def stability_suite(root_seed: int):
    for family in STRATA:
        for dataset in range(STABILITY_DATASETS_PER_STRATUM):
            variant = dataset % VARIANTS_PER_STRATUM
            instance, truth = generate_case(
                _case_seed(root_seed, family, dataset, "stability-data"),
                family,
                SCALES[dataset % 3],
                variant,
                SIGNAL_BANDS[dataset % 3],
            )
            truth["dataset_id"] = f"stability:{family}:{dataset}"
            truth["stability_only"] = True
            for candidate_index in range(STABILITY_SEEDS_PER_DATASET):
                yield {
                    "instance": instance,
                    "truth": dict(truth),
                    "candidate_seed": _case_seed(
                        root_seed, family, candidate_index, f"stability-{dataset}"
                    )
                    % (2**31),
                }


def build_suite(root_seed: int, reps_per_stratum: int) -> list[dict]:
    return list(iter_suite(root_seed, reps_per_stratum))


def panel_fingerprint(root_seed: int, purpose: str) -> str:
    return hashlib.sha256(
        f"{PANEL_VERSION}:{FAMILY_DEFINITION_SHA256}:{purpose}:{root_seed:064x}".encode()
    ).hexdigest()
