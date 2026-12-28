"""Coverage-recall, element-distribution balance, and N_eff aggregation.

All terms are computed strictly on the ``passed`` subset (structures that are
stable, jointly unique across all five generation seeds, novel against the
Alex-MP reference hull, and prototype-novel against ``MP-20 train``).  This
defeats 50/50 bimodal mixture attacks where half the batch mimics reference
coverage while the other half floods stacking polytypes.

Headline metric (pure smooth product, zero hard anti-collapse thresholds):

    N_eff = n_unique_novel_proto * COV-R(passed -> R) * (1 - JSD_elem(passed || R))

where ``R`` is hidden ``MP-20 test`` (9,046) during final verification and
``MP-20 val`` (9,047) during ``loop-test`` feedback.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance

DEFAULT_COMP_CUTOFF = 3.5
DEFAULT_STRUCT_CUTOFF = 4.0

_CRYSTAL_SYSTEMS: tuple[str, ...] = (
    "unknown",
    "triclinic",
    "monoclinic",
    "orthorhombic",
    "tetragonal",
    "trigonal",
    "hexagonal",
    "cubic",
)
_CS_INDEX = {name: idx for idx, name in enumerate(_CRYSTAL_SYSTEMS)}


def _sg_to_cs_idx(sg: int) -> int:
    if sg <= 0:
        return _CS_INDEX["unknown"]
    if sg <= 2:
        return _CS_INDEX["triclinic"]
    if sg <= 15:
        return _CS_INDEX["monoclinic"]
    if sg <= 74:
        return _CS_INDEX["orthorhombic"]
    if sg <= 142:
        return _CS_INDEX["tetragonal"]
    if sg <= 167:
        return _CS_INDEX["trigonal"]
    if sg <= 194:
        return _CS_INDEX["hexagonal"]
    if sg <= 230:
        return _CS_INDEX["cubic"]
    return _CS_INDEX["unknown"]


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Base-2 Jensen-Shannon divergence bounded in ``[0.0, 1.0]``."""
    pa = np.asarray(p, dtype=np.float64)
    qa = np.asarray(q, dtype=np.float64)
    ps = float(pa.sum())
    qs = float(qa.sum())
    if ps <= 0.0 or qs <= 0.0 or not (math.isfinite(ps) and math.isfinite(qs)):
        return 1.0
    pa = pa / ps
    qa = qa / qs
    m = 0.5 * (pa + qa)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0.0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    val = 0.5 * _kl(pa, m) + 0.5 * _kl(qa, m)
    if not math.isfinite(val):
        return 1.0
    return float(max(0.0, min(1.0, val)))


def compute_cov_r(
    ref_cf: np.ndarray,
    ref_sf: np.ndarray,
    gen_cf: np.ndarray,
    gen_sf: np.ndarray,
    comp_cutoff: float = DEFAULT_COMP_CUTOFF,
    struct_cutoff: float = DEFAULT_STRUCT_CUTOFF,
    *,
    chunk_size: int = 1024,
) -> float:
    """Compute fingerprint coverage recall ``COV-R(gen -> ref)`` in ``[0, 1]``."""
    n_ref = int(len(ref_cf))
    n_gen = int(len(gen_cf))
    if n_ref == 0 or n_gen == 0:
        return 0.0
    if len(ref_sf) != n_ref or len(gen_sf) != n_gen:
        raise ValueError("composition and structure fingerprint counts must match")
    covered = 0
    tc = float(comp_cutoff)
    ts = float(struct_cutoff)
    step = max(1, int(chunk_size))
    for start in range(0, n_ref, step):
        stop = min(n_ref, start + step)
        dc = cdist(ref_cf[start:stop], gen_cf, metric="euclidean") <= tc
        ds = cdist(ref_sf[start:stop], gen_sf, metric="euclidean") <= ts
        covered += int(np.sum(np.any(dc & ds, axis=1)))
    return float(covered) / float(n_ref)


def compute_marginals(
    passed_feats: list[dict[str, Any]],
    ref_meta: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute atom-weighted element JSD and diagnostic marginal statistics."""
    if not passed_feats or not ref_meta:
        return {
            "unique_elements": 0,
            "jsd_element": 1.0,
            "jsd_spacegroup": 1.0,
            "jsd_crystal_system": 1.0,
            "jsd_arity": 1.0,
            "w1_n_atoms": None,
        }
    ge = np.zeros(119, dtype=np.float64)
    re = np.zeros(119, dtype=np.float64)
    gs = np.zeros(231, dtype=np.float64)
    rs = np.zeros(231, dtype=np.float64)
    ga = np.zeros(21, dtype=np.float64)
    ra = np.zeros(21, dtype=np.float64)
    gc = np.zeros(len(_CRYSTAL_SYSTEMS), dtype=np.float64)
    rc = np.zeros(len(_CRYSTAL_SYSTEMS), dtype=np.float64)
    gn: list[int] = []
    rn: list[int] = []
    unique_el: set[int] = set()

    for feat in passed_feats:
        for z in feat.get("zs", ()):
            zi = int(z)
            if 1 <= zi < 119:
                ge[zi] += 1.0
                unique_el.add(zi)
        sg = int(feat.get("sg01", 0))
        sg = sg if 0 <= sg <= 230 else 0
        gs[sg] += 1.0
        gc[_sg_to_cs_idx(sg)] += 1.0
        ga[max(0, min(20, int(feat.get("arity", 0))))] += 1.0
        gn.append(int(feat.get("n_atoms", 0)))

    for ref in ref_meta:
        for z in ref.get("zs", ()):
            zi = int(z)
            if 1 <= zi < 119:
                re[zi] += 1.0
        sg = int(ref.get("sg_01", ref.get("sg01", 0)))
        sg = sg if 0 <= sg <= 230 else 0
        rs[sg] += 1.0
        rc[_sg_to_cs_idx(sg)] += 1.0
        ra[max(0, min(20, int(ref.get("arity", 0))))] += 1.0
        rn.append(int(ref.get("n_atoms", 0)))

    w1 = float(wasserstein_distance(gn, rn)) if (gn and rn) else None
    return {
        "unique_elements": int(len(unique_el)),
        "jsd_element": jensen_shannon_divergence(ge, re),
        "jsd_spacegroup": jensen_shannon_divergence(gs, rs),
        "jsd_crystal_system": jensen_shannon_divergence(gc, rc),
        "jsd_arity": jensen_shannon_divergence(ga, ra),
        "w1_n_atoms": w1 if (w1 is not None and math.isfinite(w1)) else None,
    }


def compute_effective_novel_prototypes(
    n_unique_novel_proto: int,
    cov_r: float,
    jsd_element: float,
    n_requested: int,
) -> dict[str, float]:
    """Compute the pure smooth ``N_eff`` headline and rate aliases."""
    n_proto = max(0, int(n_unique_novel_proto))
    cov = max(0.0, min(1.0, float(cov_r))) if math.isfinite(cov_r) else 0.0
    jsd_el = max(0.0, min(1.0, float(jsd_element))) if math.isfinite(jsd_element) else 1.0
    elem_balance = max(0.0, min(1.0, 1.0 - jsd_el))
    n_eff = float(n_proto) * cov * elem_balance
    denom = max(0, int(n_requested))
    if denom > 0:
        n_eff = max(0.0, min(float(denom), n_eff))
        sun_proto_rate = float(n_proto) / float(denom)
        sun_proto_cov = n_eff / float(denom)
    else:
        n_eff = 0.0
        sun_proto_rate = 0.0
        sun_proto_cov = 0.0
    return {
        "effective_novel_prototypes": n_eff,
        "sun_proto_rate": sun_proto_rate,
        "sun_proto_cov": sun_proto_cov,
        "cov_r": cov,
        "jsd_element": jsd_el,
        "element_balance": elem_balance,
    }
