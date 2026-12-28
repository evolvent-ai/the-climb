"""Deterministic LP materialization shared by public and private evaluation."""

from __future__ import annotations

from scientific_domains import scientific_domain
import hashlib
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from lp_protocol import LPInput
from kkt_verifier import verify_kkt
from pglib_dc_opf import build_multi_period_dc_lp, load_matpower
from planted_generator import generate, public_fingerprint
from mps_loader import load_mps


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fresh_lp(specification: dict[str, Any]) -> tuple[LPInput, str]:
    seed_hex = str(specification["seed_hex"])
    if len(seed_hex) != 32:
        raise ValueError("fresh instance seed must contain exactly 128 bits")
    generated = generate(
        int(seed_hex, 16),
        str(specification["profile"]),
        m=int(specification["rows"]),
        n=int(specification["columns"]),
        target_nnz=int(specification["target_nnz"]),
    )
    certificate = generated["certificate"]
    checked = verify_kkt(
        generated["matrix"], generated["objective"],
        generated["constraint_lower"], generated["constraint_upper"],
        generated["variable_lower"], generated["variable_upper"],
        certificate["primal"], certificate["dual"], certificate["reduced_cost"],
    )
    if not np.isfinite(checked.error) or checked.error > 1e-10:
        raise ValueError("generated LP does not have its promised strict KKT certificate")
    fingerprint = public_fingerprint(generated)
    return (
        LPInput(
            matrix=generated["matrix"],
            objective=generated["objective"],
            constraint_lower=generated["constraint_lower"],
            constraint_upper=generated["constraint_upper"],
            variable_lower=generated["variable_lower"],
            variable_upper=generated["variable_upper"],
        ),
        fingerprint,
    )


def case_source_path(
    specification: dict[str, Any], *, private_root: Path = Path("/opt/task_grader/private"),
) -> Path:
    """Resolve signed private asset layout separately from its historical root.

    Private panels stage flat application_inputs/<filename> assets. Keep the
    recorded case_path unchanged for calibration keys and suite byte identity.
    Public source paths retain their declared location.
    """
    recorded = PurePosixPath(str(specification["case_path"]))
    if recorded.is_absolute() and recorded.parts[-3:-1] == ("private", "application_inputs"):
        source = private_root / "application_inputs" / recorded.name
    else:
        source = Path(recorded)
    return source.resolve(strict=True)


def _perturb_objective(lp: LPInput, specification: dict[str, Any]) -> LPInput:
    """Scale nonzero objective entries by 1 + U(-scale, scale), preserving feasible set and signs."""
    seed = specification.get("objective_perturbation_seed")
    if seed is None:
        return lp
    scale = float(specification.get("objective_perturbation_scale", 0.0))
    if not np.isfinite(scale) or scale < 0.0 or scale >= 0.5:
        raise ValueError("objective_perturbation_scale must satisfy 0 <= scale < 0.5")
    if scale == 0.0:
        return lp
    objective = np.array(lp.objective, dtype=np.float64, copy=True)
    nonzero = objective != 0.0
    nnz = int(np.count_nonzero(nonzero))
    if nnz > 0:
        rng = np.random.default_rng(int(seed))
        objective[nonzero] *= 1.0 + rng.uniform(-scale, scale, size=nnz)
    return LPInput(
        matrix=lp.matrix,
        objective=objective,
        constraint_lower=lp.constraint_lower,
        constraint_upper=lp.constraint_upper,
        variable_lower=lp.variable_lower,
        variable_upper=lp.variable_upper,
    )


def real_lp(specification: dict[str, Any]) -> tuple[LPInput, str]:
    source = case_source_path(specification)
    expected = str(specification["case_sha256"])
    actual = _sha256(source)
    if actual != expected:
        raise ValueError("real-track source hash mismatch")
    if specification.get("format") == "mps":
        return lp_fingerprint(_perturb_objective(load_mps(source), specification))
    periods = int(specification["periods"])
    multipliers = np.asarray(specification["demand_multipliers"], dtype=np.float64)
    if multipliers.shape != (periods,):
        raise ValueError("real-track demand multiplier count does not match periods")
    lp = build_multi_period_dc_lp(
        load_matpower(source),
        periods=periods,
        demand_multipliers=multipliers,
        cost_segments=int(specification["cost_segments"]),
        cost_mode=str(specification.get("cost_mode", "epigraph")),
        period_minutes=float(specification.get("period_minutes", 60.0)),
        default_ramp_fraction=float(specification.get("default_ramp_fraction", 0.25)),
    )
    return lp_fingerprint(_perturb_objective(lp, specification))


def lp_fingerprint(lp: LPInput) -> tuple[LPInput, str]:
    """Bind dimensions and every numeric coefficient, independent of file names."""
    digest = hashlib.sha256()
    digest.update(np.asarray(lp.matrix.shape, dtype="<i8").tobytes())
    for array in (
        lp.matrix.indptr,
        lp.matrix.indices,
        lp.matrix.data,
        lp.objective,
        lp.constraint_lower,
        lp.constraint_upper,
        lp.variable_lower,
        lp.variable_upper,
    ):
        digest.update(np.ascontiguousarray(array).view(np.uint8))
    return lp, digest.hexdigest()



def case_algorithm_seed(base: int, fingerprint: str) -> int:
    return int.from_bytes(hashlib.blake2b(
        bytes.fromhex(fingerprint), key=base.to_bytes(8, "big"),
        digest_size=8, person=scientific_domain("case_seed"),
    ).digest(), "big")
