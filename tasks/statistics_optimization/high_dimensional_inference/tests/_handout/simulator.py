"""Public Level-3 DGP: strict-sparse iid finite-moment linear models with entrywise MAR."""

from __future__ import annotations
import hashlib
import math
import numpy as np

PANEL_VERSION = "frontierstats-hdci-research-public-v4"
SCIENTIFIC_LEVEL = 3
PUBLIC_FAMILIES = (
    "student_t55_smooth_mar",
    "student_t7_nonlinear_mar",
    "symmetric_pareto_mar",
    "skew_t_mar",
    "overlap_boundary_t_mar",
)
SCALE_SPECS = {
    "small": ((176, 193), (256, 321), (8, 10)),
    "medium": ((152, 177), (320, 401), (9, 11)),
    "large": ((128, 153), (400, 481), (10, 13)),
}
SCALES = tuple(SCALE_SPECS)
SIGNAL_BANDS = ("below", "boundary", "above")
MODEL_FAMILIES = ("linear",)
TARGET_COUNT = 6
MAR_PROPENSITY_FLOOR = 0.35
FINITE_MOMENT_ORDER = 4.25


def _case_seed(root: int, *parts: object) -> int:
    payload = ":".join((str(root), *(str(x) for x in parts))).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63)


def _unit_t(rng: np.random.Generator, df: float, shape: tuple[int, ...]) -> np.ndarray:
    return rng.standard_t(df, size=shape) / math.sqrt(df / (df - 2.0))


def _innovations(rng: np.random.Generator, n: int, p: int, family: str) -> np.ndarray:
    if family == "student_t7_nonlinear_mar":
        return _unit_t(rng, 7.0, (n, p))
    if family == "symmetric_pareto_mar":
        shape = 5.5
        magnitude = (rng.pareto(shape, size=(n, p)) + 1.0) * math.sqrt(
            (shape - 2.0) / shape
        )
        return rng.choice((-1.0, 1.0), size=(n, p)) * magnitude
    raw = _unit_t(rng, 5.5, (n, p))
    if family == "skew_t_mar":
        # Use the population E|T| so rows remain independent.
        df = 5.5
        expected_abs = (
            (2.0 * math.sqrt(df) * math.gamma((df + 1.0) / 2.0))
            / ((df - 1.0) * math.sqrt(math.pi) * math.gamma(df / 2.0))
            / math.sqrt(df / (df - 2.0))
        )
        raw = (raw + 0.22 * (np.abs(raw) - expected_abs)) / 1.03
    return raw


def _design(rng: np.random.Generator, n: int, p: int, family: str) -> np.ndarray:
    innovations = _innovations(rng, n, p, family)
    rho = {
        "student_t55_smooth_mar": 0.25,
        "student_t7_nonlinear_mar": 0.42,
        "symmetric_pareto_mar": 0.20,
        "skew_t_mar": 0.32,
        "overlap_boundary_t_mar": 0.48,
    }[family]
    x = innovations.copy()
    for j in range(1, p):
        x[:, j] = rho * x[:, j - 1] + math.sqrt(1 - rho**2) * innovations[:, j]
    return x


def _mar_mask(rng: np.random.Generator, complete: np.ndarray, family: str):
    a = np.clip(complete[:, :3], -2.5, 2.5)
    score = 0.50 * a[:, 0] - 0.36 * a[:, 1] + 0.18 * a[:, 2]
    if family == "student_t7_nonlinear_mar":
        score += 0.16 * a[:, 2] ** 2
    base = 0.66 if family != "overlap_boundary_t_mar" else 0.52
    propensity = np.clip(
        base
        + 0.16 * np.tanh(score)[:, None]
        + rng.uniform(-0.07, 0.07, complete.shape[1])[None, :],
        MAR_PROPENSITY_FLOOR,
        0.96,
    )
    propensity[:, :3] = 1.0
    observed = rng.random(complete.shape) < propensity
    return np.where(observed, complete, 0.0), observed, float(propensity.min())


def _parameters(rng: np.random.Generator, n: int, p: int, s: int, band: str):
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
    amp = {"below": 0.72, "boundary": 1.0, "above": 1.38}[band] * math.sqrt(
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
    return beta, contrasts, matrix, local_alternative


def generate_case(
    seed: int, family: str, scale: str = "medium", signal_band: str = "boundary"
):
    if (
        family not in PUBLIC_FAMILIES
        or scale not in SCALE_SPECS
        or signal_band not in SIGNAL_BANDS
    ):
        raise ValueError("unknown public family, scale, or signal band")
    rng = np.random.default_rng(seed)
    (nl, nh), (pl, ph), (sl, sh) = SCALE_SPECS[scale]
    n, p, s = (
        int(rng.integers(nl, nh)),
        int(rng.integers(pl, ph)),
        int(rng.integers(sl, sh)),
    )
    complete = _design(rng, n, p, family)
    beta, contrasts, matrix, local = _parameters(rng, n, p, s, signal_band)
    sigma = float(rng.uniform(0.80, 1.15))
    y = np.einsum("ij,j->i", complete, beta, optimize=False) + sigma * _unit_t(
        rng, 5.5, (n,)
    )
    x, observed, floor = _mar_mask(rng, complete, family)
    miss = 1.0 - float(observed.mean())
    widths = (
        2.0
        * 3.20
        * sigma
        * (1.0 + 1.05 * miss)
        * np.sqrt(np.sum(matrix**2, axis=1))
        / math.sqrt(n)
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
        "stratum": f"public:{family}",
        "family_id": f"public:{family}:{scale}:{signal_band}",
        "scale": scale,
        "signal_band": signal_band,
        "model_family": "linear",
        "factor_count": 0,
        "sparsity": s,
        "propensity_floor": floor,
        "finite_moment_order": FINITE_MOMENT_ORDER,
        "target_values": np.einsum("ij,j->i", matrix, beta, optimize=False).tolist(),
        "reference_width": widths.tolist(),
        "local_alternative": local,
        "stability_only": False,
    }
    return instance, truth


def iter_suite(seed: int, reps_per_family: int):
    if seed < 0 or reps_per_family < 1:
        raise ValueError("invalid suite arguments")
    descriptors = [(f, r) for f in PUBLIC_FAMILIES for r in range(reps_per_family)]
    rng = np.random.default_rng(_case_seed(seed, "order", reps_per_family))
    rng.shuffle(descriptors)
    for family, rep in descriptors:
        scale, band = SCALES[rep % 3], SIGNAL_BANDS[(rep // 3) % 3]
        instance, truth = generate_case(
            _case_seed(seed, family, rep, "data"), family, scale, band
        )
        truth["dataset_id"] = f"public:{family}:{rep}"
        yield {
            "instance": instance,
            "truth": truth,
            "candidate_seed": _case_seed(seed, family, rep, "candidate") % (2**31),
        }


def build_suite(seed: int, reps_per_family: int) -> list[dict]:
    return list(iter_suite(seed, reps_per_family))
