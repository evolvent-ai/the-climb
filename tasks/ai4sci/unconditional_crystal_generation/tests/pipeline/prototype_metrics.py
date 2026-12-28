"""Species-blind crystal prototype classification and pure-pymatgen fingerprints.

Uses only ``pymatgen``, ``spglib``, ``numpy``, and ``scipy`` (all already pinned
in the frozen task runtime; zero new dependencies).

Key design points:
- Species anonymization replaces every site with ``"H"`` *before* calling
  ``get_primitive_structure``.  This avoids a subtle pitfall in pymatgen's
  ``StructureMatcher(..., primitive_cell=True, comparator=FrameworkComparator())``,
  which performs species-aware primitive reduction before comparing frameworks
  and therefore misses ordered supercell substitutions (e.g. 12-atom HCP
  ``Gd7Lu5`` vs 2-atom HCP).
- ``spglib`` symmetry failures never abort a batch: any exception, ``None``
  dataset, or out-of-range space-group number returns ``(0, None)``.
- Per-structure fingerprint failures return ``None`` rather than aborting.
- Extreme aspect-ratio cells (``max(abc) / min(abc) > 5.0``) skip divisor
  supercell matching and mismatched-ratio exact matches to prevent combinatorial
  ``StructureMatcher`` DoS stalls on needle/slab stacking polytypes.
- Prototype novelty is the strict union: a relaxed candidate is marked *seen*
  relative to ``MP-20 train`` if it matches under *either* the upgraded
  ``H-prim(0.25/0.45) + divisor supercell StructureMatcher`` *or* its
  species-blind ``spglib`` anonymous AFLOW-style prototype label
  (``symprec=0.1``) appears in ``train``.  This simultaneously blocks
  isopointal strain/jitter escape and collapses amorphous ``P1`` structures
  (``aP{n}_1_a{n}`` is already present in ``MP-20 train``).
"""
from __future__ import annotations

import csv
import math
import multiprocessing
import os
import sys
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable

import numpy as np

CACHE_SCHEMA = "task.crystalgen_sun.coverage_cache.v1"
DEFAULT_SYMPREC = 0.1
DEFAULT_ANGLE_TOL = 5.0
DEFAULT_PRIM_TOL = 0.25
FALLBACK_PRIM_TOL = 0.45
DEFAULT_LTOL = 0.2
DEFAULT_STOL = 0.3
MAX_ASPECT_RATIO_FOR_SUPERCELL = 5.0
MAX_ASPECT_REL_DIFF = 0.35
SUPERCELL_DIVISORS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 17, 19)
EXACT_MATCH_TOPK = 64
EXACT_MATCH_FP_RADIUS = 8.0
SUPERCELL_MATCH_TOPK = 12
SUPERCELL_MATCH_FP_RADIUS = 7.0
SMALL_GROUP_EXACT_LIMIT = 24
SMALL_GROUP_SUPERCELL_LIMIT = 16
DEFECT_MAX_SITES = 2
DEFECT_MIN_ATOMS = 5
DEFECT_MAX_FRACTION = 0.25
DEFECT_LTOL = 0.12
DEFECT_STOL = 0.18
DEFECT_RMS_TOL = 0.12
DEFECT_ANGLE_TOL = 4.0
DEFECT_MAX_SUPERCELL_MULT = 21
DEFECT_MATCH_TOPK = 24
DEFECT_MATCH_FP_RADIUS = 10.0
DEFECT_MAX_LATTICE_MAPS = 32
DEFECT_DELTAS = (1, 2, -1, -2, 0)

# Indices in the 32-d local-geometry fingerprint that are strictly invariant to
# uniform lattice scaling (excludes log(V/N) at index 24 and packing fraction
# at index 25).
SCALE_INV_IDX: list[int] = list(range(24)) + [26, 27, 28, 29, 30, 31]

CRYSTAL_SYSTEMS: tuple[str, ...] = (
    "unknown",
    "triclinic",
    "monoclinic",
    "orthorhombic",
    "tetragonal",
    "trigonal",
    "hexagonal",
    "cubic",
)

_FALLBACK_X: dict[int, float] = {
    2: 4.16, 10: 4.79, 18: 3.24, 36: 3.00, 54: 2.60, 86: 2.20,
    61: 1.13, 63: 1.20, 70: 1.10, 84: 2.00, 85: 2.20, 87: 0.70, 88: 0.90,
    89: 1.10, 91: 1.50, 93: 1.36, 94: 1.28,
}
_FALLBACK_R: dict[int, float] = {
    2: 0.31, 10: 0.38, 18: 0.71, 36: 0.88, 54: 1.08, 86: 1.20,
    61: 1.85, 85: 1.27, 87: 2.60, 88: 2.15, 89: 1.95, 91: 1.80, 93: 1.75, 94: 1.75,
}
_RDF_CENTERS = np.linspace(0.5, 3.0, 24, dtype=np.float64)
_RDF_SIGMA = 0.14
_RDF_DR = float(_RDF_CENTERS[1] - _RDF_CENTERS[0])

_ELEM_TABLE: np.ndarray | None = None
_WORKER_THREAD_LIMIT: Any = None
_WORKER_TRAIN_REPS: dict[int, tuple[list[dict[str, Any]], np.ndarray]] | None = None
_WORKER_TRAIN_AF_ANON: frozenset[str] | None = None


def _limit_blas_threads() -> Any:
    """Pin BLAS/OpenMP pools to 1 thread to prevent oversubscription."""
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    try:
        from threadpoolctl import threadpool_limits

        return threadpool_limits(limits=1)
    except Exception:
        return None


def _get_elem_table() -> np.ndarray:
    global _ELEM_TABLE
    if _ELEM_TABLE is not None:
        return _ELEM_TABLE
    from pymatgen.core import Element

    tbl = np.zeros((119, 8), dtype=np.float64)
    for z in range(1, 104):
        el = Element.from_Z(z)
        x = el.X
        if x is None or not math.isfinite(float(x)):
            x = _FALLBACK_X.get(z, 1.5)
        r = el.atomic_radius
        if r is None or not math.isfinite(float(r)):
            r = el.atomic_radius_calculated
        if r is None or not math.isfinite(float(r)):
            r = _FALLBACK_R.get(z, 1.5)
        mend = el.mendeleev_no if el.mendeleev_no is not None else float(z)
        val_e = 0.0
        try:
            es = el.electronic_structure
            if "]" in es:
                es = es.split("]", 1)[1]
            for tok in es.replace(".", " ").split():
                for ch_i, ch in enumerate(tok):
                    if ch in "spdfg":
                        num = tok[ch_i + 1:]
                        if num.isdigit():
                            val_e += int(num)
                        break
        except Exception:
            val_e = float(el.group)
        tbl[z] = [
            float(z),
            float(el.atomic_mass),
            float(el.row),
            float(el.group),
            float(mend),
            float(x),
            float(r),
            float(val_e),
        ]
    _ELEM_TABLE = tbl
    return tbl


def _sph_harm(l_val: int, m: np.ndarray, theta_polar: np.ndarray, phi_az: np.ndarray) -> np.ndarray:
    """Compute spherical harmonics across SciPy <1.15 and >=1.15 (1.17+ drops sph_harm)."""
    import scipy.special as sp_special

    fn = getattr(sp_special, "sph_harm_y", None)
    if fn is not None:
        return fn(l_val, m, theta_polar, phi_az)
    return sp_special.sph_harm(m, l_val, phi_az, theta_polar)


def sg_to_crystal_system(sg: int) -> str:
    if sg <= 0:
        return "unknown"
    if sg <= 2:
        return "triclinic"
    if sg <= 15:
        return "monoclinic"
    if sg <= 74:
        return "orthorhombic"
    if sg <= 142:
        return "tetragonal"
    if sg <= 167:
        return "trigonal"
    if sg <= 194:
        return "hexagonal"
    if sg <= 230:
        return "cubic"
    return "unknown"


def _pearson_centering(int_symbol: str, sg: int) -> str:
    if not int_symbol:
        return "P"
    if sg in (146, 148, 155, 160, 161, 166, 167):
        return "R"
    c = int_symbol[0]
    if c in ("A", "B", "C"):
        return "S"
    if c in ("P", "I", "F", "R"):
        return c
    return "P"


def _pearson_crystal(sg: int) -> str:
    if sg <= 2:
        return "a"
    if sg <= 15:
        return "m"
    if sg <= 74:
        return "o"
    if sg <= 142:
        return "t"
    if sg <= 194:
        return "h"
    return "c"


def _anon_stoich(counts: list[int]) -> str:
    if not counts:
        return ""
    g = math.gcd(*counts)
    red = sorted((c // g for c in counts), reverse=True)
    parts = []
    for i, c in enumerate(red):
        lbl = chr(ord("A") + i) if i < 26 else f"X{i}"
        parts.append(lbl if c == 1 else f"{lbl}{c}")
    return "".join(parts)


def lattice_aspect_ratio(structure: Any) -> float:
    """Return max(a, b, c) / max(min(a, b, c), 1e-3), or inf on failure."""
    try:
        abc = structure.lattice.abc
        lo = min(float(v) for v in abc)
        hi = max(float(v) for v in abc)
        if not (math.isfinite(lo) and math.isfinite(hi)):
            return float("inf")
        return hi / max(lo, 1e-3)
    except Exception:
        return float("inf")


def compute_aflow_label(
    structure: Any,
    symprec: float = DEFAULT_SYMPREC,
    anonymous: bool = False,
    angle_tolerance: float = DEFAULT_ANGLE_TOL,
) -> tuple[int, str | None]:
    """Return ``(spacegroup_number, aflow_like_label)`` safely via ``spglib``.

    Never raises on pathological structures: any symmetry failure yields
    ``(0, None)``.
    """
    try:
        import spglib

        n_sites = len(structure)
        if n_sites <= 0:
            return 0, None
        matrix = np.asarray(structure.lattice.matrix, dtype=np.float64)
        frac = np.asarray(structure.frac_coords, dtype=np.float64)
        if not (np.all(np.isfinite(matrix)) and np.all(np.isfinite(frac))):
            return 0, None
        nums = (
            np.ones(n_sites, dtype=np.int32)
            if anonymous
            else np.asarray([int(sp.Z) for sp in structure.species], dtype=np.int32)
        )
        ds = spglib.get_symmetry_dataset(
            (matrix, frac, nums),
            symprec=float(symprec),
            angle_tolerance=float(angle_tolerance),
        )
        if ds is None:
            return 0, None
        sg = int(ds.number)
        if sg <= 0 or sg > 230:
            return 0, None
        int_sym = str(ds.international)
        std_types = np.asarray(ds.std_types, dtype=np.int32)
        n_conv = int(len(std_types))
        pearson = f"{_pearson_crystal(sg)}{_pearson_centering(int_sym, sg)}{n_conv}"
        std_cell = (
            np.asarray(ds.std_lattice, dtype=np.float64),
            np.asarray(ds.std_positions, dtype=np.float64),
            std_types,
        )
        ds_std = spglib.get_symmetry_dataset(
            std_cell,
            symprec=float(symprec),
            angle_tolerance=float(angle_tolerance),
        )
        use_ds = ds_std if ds_std is not None else ds
        use_types = std_types if ds_std is not None else nums
        eq = np.asarray(use_ds.equivalent_atoms)
        wycks = list(use_ds.wyckoffs)
        if anonymous:
            seen_eq: set[int] = set()
            w_counts: Counter[str] = Counter()
            for idx in range(len(eq)):
                e = int(eq[idx])
                if e not in seen_eq:
                    seen_eq.add(e)
                    w_counts[wycks[idx]] += 1
            w_str = "".join(
                f"{k}{v if v > 1 else ''}" for k, v in sorted(w_counts.items())
            )
            return sg, f"{pearson}_{sg}_{w_str}"
        sp_counts: Counter[int] = Counter(int(t) for t in use_types)
        sp_wycks: dict[int, Counter[str]] = defaultdict(Counter)
        seen_eq = set()
        for idx in range(len(eq)):
            e = int(eq[idx])
            if e not in seen_eq:
                seen_eq.add(e)
                sp_wycks[int(use_types[idx])][wycks[idx]] += 1
        groups = []
        for t, cnt in sp_counts.items():
            w_str = "".join(
                f"{k}{v if v > 1 else ''}" for k, v in sorted(sp_wycks[t].items())
            )
            groups.append((-cnt, w_str, cnt))
        groups.sort()
        stoich = _anon_stoich([g[2] for g in groups])
        wyck_part = "_".join(g[1] for g in groups)
        return sg, f"{stoich}_{pearson}_{sg}_{wyck_part}"
    except Exception:
        return 0, None


def compute_comp_fp(structure: Any) -> np.ndarray | None:
    """Compute the 34-d elemental composition fingerprint (or ``None`` on error)."""
    try:
        zs = np.array([int(sp.Z) for sp in structure.species], dtype=np.int32)
        if zs.size == 0 or np.any((zs < 1) | (zs >= 119)):
            return None
        props = _get_elem_table()[zs]
        _, counts = np.unique(zs, return_counts=True)
        fracs = counts / counts.sum()
        fp = np.concatenate([
            props.mean(axis=0),
            props.std(axis=0),
            props.min(axis=0),
            props.max(axis=0),
            [
                float(len(counts)),
                float(-np.sum(fracs * np.log(np.clip(fracs, 1e-12, 1.0)))),
            ],
        ]).astype(np.float64)
        return fp if np.all(np.isfinite(fp)) else None
    except Exception:
        return None


def compute_struct_fp(structure: Any) -> np.ndarray | None:
    """Compute the 32-d local-geometry fingerprint (or ``None`` on error)."""
    try:
        n = len(structure)
        vol = float(structure.volume)
        if n <= 0 or not math.isfinite(vol) or vol <= 1e-6:
            return None
        tbl = _get_elem_table()
        zs = [int(sp.Z) for sp in structure.species]
        if any(z < 1 or z >= 119 for z in zs):
            return None
        vpa = vol / n
        r_ws = vpa ** (1.0 / 3.0)
        rcut = min(3.3 * r_ws, 12.0)
        all_nbrs = structure.get_all_neighbors(r=rcut)
        atom_vol = sum((4.0 / 3.0) * math.pi * (tbl[z, 6] ** 3) for z in zs)
        pack = min(atom_vol / vol, 5.0)
        rdf = np.zeros(len(_RDF_CENTERS), dtype=np.float64)
        econs: list[float] = []
        q4s: list[float] = []
        q6s: list[float] = []
        d_mins: list[float] = []
        cart = structure.cart_coords
        for i, nbrs in enumerate(all_nbrs):
            if not nbrs:
                econs.append(0.0)
                q4s.append(0.0)
                q6s.append(0.0)
                continue
            dists = np.array([nb.nn_distance for nb in nbrs], dtype=np.float64)
            mask = dists > 1e-4
            dists = dists[mask]
            if len(dists) == 0:
                econs.append(0.0)
                q4s.append(0.0)
                q6s.append(0.0)
                continue
            u = dists / r_ws
            diff = (u[:, None] - _RDF_CENTERS[None, :]) / _RDF_SIGMA
            rdf += np.exp(-0.5 * diff * diff).sum(axis=0)
            dmin = float(dists.min())
            d_mins.append(dmin / r_ws)
            ratios = np.clip(dists / max(dmin, 1e-3), 1.0, 5.0)
            w = np.exp(1.0 - np.power(ratios, 6.0))
            w_sum = float(w.sum())
            econs.append(w_sum)
            keep = w > 1e-3
            if keep.any() and w_sum > 1e-6:
                origin = cart[i]
                idxs = np.where(mask)[0][keep]
                vecs = np.array([nbrs[idx].coords - origin for idx in idxs], dtype=np.float64)
                norms = np.linalg.norm(vecs, axis=1)
                valid = norms > 1e-6
                if valid.any():
                    vecs = vecs[valid] / norms[valid, None]
                    wk = w[keep][valid]
                    wk = wk / wk.sum()
                    theta = np.arccos(np.clip(vecs[:, 2], -1.0, 1.0))
                    phi = np.arctan2(vecs[:, 1], vecs[:, 0])
                    for l_val, out_list in ((4, q4s), (6, q6s)):
                        ms = np.arange(-l_val, l_val + 1)
                        ylm = _sph_harm(l_val, ms[None, :], theta[:, None], phi[:, None])
                        qlm = (wk[:, None] * ylm).sum(axis=0)
                        ql = math.sqrt(
                            (4.0 * math.pi / (2 * l_val + 1))
                            * float(np.sum(np.abs(qlm) ** 2))
                        )
                        out_list.append(ql)
                else:
                    q4s.append(0.0)
                    q6s.append(0.0)
            else:
                q4s.append(0.0)
                q6s.append(0.0)
        rdf = rdf / (n * 4.0 * math.pi * (_RDF_CENTERS ** 2) * _RDF_DR)
        rdf = np.clip(rdf, 0.0, 20.0)
        scalars = np.array(
            [
                math.log(max(vpa, 1e-3)),
                pack,
                min(d_mins) if d_mins else 0.0,
                float(np.mean(econs)),
                float(np.std(econs)),
                float(np.mean(q4s)),
                float(np.mean(q6s)),
                float(np.std(q6s)),
            ],
            dtype=np.float64,
        )
        fp = np.concatenate([rdf, scalars])
        return fp if np.all(np.isfinite(fp)) else None
    except Exception:
        return None


def anonymize_prim(structure: Any, tol: float = DEFAULT_PRIM_TOL) -> dict[str, Any] | None:
    """Replace all species with ``"H"`` *before* Niggli primitive reduction."""
    from pymatgen.core import Structure

    try:
        s_h = Structure(structure.lattice, ["H"] * len(structure), structure.frac_coords)
        sp = s_h.get_primitive_structure(tolerance=float(tol))
        try:
            sp = sp.get_reduced_structure("niggli")
        except Exception:
            pass
        mat = np.asarray(sp.lattice.matrix, dtype=np.float32)
        frac = np.asarray(sp.frac_coords, dtype=np.float32)
        if not (np.all(np.isfinite(mat)) and np.all(np.isfinite(frac))) or len(sp) <= 0:
            return None
        return {"matrix": mat, "frac": frac, "n": int(len(sp))}
    except Exception:
        return None


def featurize_structure(structure: Any, symprec: float = DEFAULT_SYMPREC) -> dict[str, Any]:
    """Compute all symmetry, prototype, and fingerprint fields for one crystal."""
    sg01, af01 = compute_aflow_label(structure, symprec=symprec, anonymous=False)
    sg_anon01, af_anon01 = compute_aflow_label(structure, symprec=symprec, anonymous=True)
    cfp = compute_comp_fp(structure)
    sfp = compute_struct_fp(structure)
    hp = anonymize_prim(structure, tol=DEFAULT_PRIM_TOL)
    try:
        zs = [int(sp.Z) for sp in structure.species]
    except Exception:
        zs = []
    return {
        "zs": zs,
        "arity": len(set(zs)),
        "n_atoms": int(len(zs)),
        "sg01": int(sg01),
        "af01": af01,
        "sg_anon01": int(sg_anon01),
        "af_anon01": af_anon01,
        "cfp": cfp,
        "sfp": sfp,
        "hp": hp,
    }


def _featurize_worker_init() -> None:
    global _WORKER_THREAD_LIMIT
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    warnings.filterwarnings("ignore")
    _WORKER_THREAD_LIMIT = _limit_blas_threads()


def _featurize_cif_chunk(cifs: list[str]) -> list[dict[str, Any]]:
    from pymatgen.core import Structure

    out = []
    for cif in cifs:
        try:
            st = Structure.from_str(cif, fmt="cif")
            out.append(featurize_structure(st))
        except Exception:
            out.append({
                "zs": [], "arity": 0, "n_atoms": 0,
                "sg01": 0, "af01": None, "sg_anon01": 0, "af_anon01": None,
                "cfp": None, "sfp": None, "hp": None,
            })
    return out


def _featurize_dict_chunk(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from pymatgen.core import Structure

    out = []
    for rec in records:
        try:
            st = Structure.from_dict(rec)
            out.append(featurize_structure(st))
        except Exception:
            out.append({
                "zs": [], "arity": 0, "n_atoms": 0,
                "sg01": 0, "af01": None, "sg_anon01": 0, "af_anon01": None,
                "cfp": None, "sfp": None, "hp": None,
            })
    return out


def _safe_mp_context():
    """Return a fork context when safe (CPU-only, no initialized CUDA context).

    ``prepare_coverage_pool.py`` and ``score_worker.py --mode aggregate`` load
    this module by explicit file path under ``python -I``, so ``spawn`` workers
    cannot import an arbitrary module name without exposing mutable sys.path.
    Both callers run pure CPU with ``CUDA_VISIBLE_DEVICES=""`` and 1-thread BLAS.
    """
    if os.name != "posix":
        return None
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            if torch_mod.cuda.is_initialized():
                return None
        except Exception:
            return None
    try:
        return multiprocessing.get_context("fork")
    except ValueError:
        return None


def featurize_structures(
    structures: list[Any], *, max_workers: int | None = None
) -> list[dict[str, Any]]:
    """Featurize structures deterministically, using CPU workers for large batches."""
    if not structures:
        return []
    workers = _resolve_workers(max_workers)
    ctx = _safe_mp_context() if (workers > 1 and len(structures) >= 64) else None
    if ctx is None:
        return [featurize_structure(s) for s in structures]
    _limit_blas_threads()
    dicts = [s.as_dict() for s in structures]
    chunk_size = max(16, (len(dicts) + workers * 2 - 1) // (workers * 2))
    chunks = [dicts[i:i + chunk_size] for i in range(0, len(dicts), chunk_size)]
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=ctx, initializer=_featurize_worker_init
    ) as pool:
        for part in pool.map(_featurize_dict_chunk, chunks):
            results.extend(part)
    return results


def _resolve_workers(max_workers: int | None) -> int:
    if max_workers is not None:
        return max(1, int(max_workers))
    env = os.environ.get("TASK_PROTO_WORKERS", "")
    if env.isdigit() and int(env) > 0:
        return int(env)
    return max(1, min(16, os.cpu_count() or 1))


def _cluster_one_n_group(
    args: tuple[int, list[tuple[dict[str, Any], np.ndarray]]],
) -> tuple[int, list[dict[str, Any]], np.ndarray]:
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure

    n, items = args
    sm = StructureMatcher(
        ltol=DEFAULT_LTOL,
        stol=DEFAULT_STOL,
        angle_tol=DEFAULT_ANGLE_TOL,
        primitive_cell=False,
        scale=True,
        attempt_supercell=False,
    )
    rep_structs: list[Any] = []
    rep_hps: list[dict[str, Any]] = []
    rep_ars: list[float] = []
    fp_dim = int(len(items[0][1])) if items else 0
    fp_buf = np.empty((len(items), fp_dim), dtype=np.float32)
    n_reps = 0
    for hp, fp in items:
        q = Structure(hp["matrix"], ["H"] * n, hp["frac"])
        q_ar = lattice_aspect_ratio(q)
        matched = False
        if n_reps > 0:
            if n_reps <= SMALL_GROUP_EXACT_LIMIT:
                cands: Any = range(n_reps)
            else:
                dists = np.linalg.norm(fp_buf[:n_reps] - fp[None, :], axis=1)
                order = np.argsort(dists)[:EXACT_MATCH_TOPK]
                cands = [int(ci) for ci in order if float(dists[ci]) <= EXACT_MATCH_FP_RADIUS]
            for ci in cands:
                r_ar = rep_ars[ci]
                if (
                    max(q_ar, r_ar) > MAX_ASPECT_RATIO_FOR_SUPERCELL
                    and abs(q_ar - r_ar) / max(q_ar, r_ar) > MAX_ASPECT_REL_DIFF
                ):
                    continue
                try:
                    if sm.fit(rep_structs[ci], q):
                        matched = True
                        break
                except Exception:
                    continue
        if not matched:
            rep_structs.append(q)
            rep_hps.append(hp)
            fp_buf[n_reps] = fp
            n_reps += 1
            rep_ars.append(q_ar)
    return n, rep_hps, fp_buf[:n_reps].copy()


def cluster_train_hprim(
    hprims: list[dict[str, Any] | None],
    sf_inv: np.ndarray,
    sf_valid: np.ndarray,
    *,
    max_workers: int | None = None,
) -> dict[int, tuple[list[dict[str, Any]], np.ndarray]]:
    """Deterministically cluster ``train`` ``H``-primitive cells grouped by site count ``n``."""
    by_n: dict[int, list[tuple[dict[str, Any], np.ndarray]]] = defaultdict(list)
    for idx, hp in enumerate(hprims):
        if hp is not None and bool(sf_valid[idx]):
            by_n[int(hp["n"])].append((hp, np.asarray(sf_inv[idx], dtype=np.float32)))

    if not by_n:
        return {}
    # Schedule largest n-groups first for balanced parallel wall-clock time;
    # every n-group is independent and reassembled in sorted(n) order.
    work = [(n, by_n[n]) for n in sorted(by_n, key=lambda k: (-len(by_n[k]), k))]
    workers = _resolve_workers(max_workers)
    ctx = _safe_mp_context() if (workers > 1 and len(work) > 1 and len(hprims) >= 256) else None
    raw_results: dict[int, tuple[list[dict[str, Any]], np.ndarray]] = {}
    if ctx is None:
        for item in work:
            n, rep_hps, rep_mat = _cluster_one_n_group(item)
            if rep_hps:
                raw_results[n] = (rep_hps, rep_mat)
    else:
        _limit_blas_threads()
        with ProcessPoolExecutor(
            max_workers=min(workers, len(work)),
            mp_context=ctx,
            initializer=_featurize_worker_init,
        ) as pool:
            for n, rep_hps, rep_mat in pool.map(_cluster_one_n_group, work):
                if rep_hps:
                    raw_results[n] = (rep_hps, rep_mat)
    return {n: raw_results[n] for n in sorted(raw_results)}


def _match_worker_init(
    train_reps: dict[int, tuple[list[dict[str, Any]], np.ndarray]],
    train_af_anon: frozenset[str],
) -> None:
    global _WORKER_THREAD_LIMIT, _WORKER_TRAIN_REPS, _WORKER_TRAIN_AF_ANON
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    warnings.filterwarnings("ignore")
    _WORKER_THREAD_LIMIT = _limit_blas_threads()
    _WORKER_TRAIN_REPS = train_reps
    _WORKER_TRAIN_AF_ANON = train_af_anon


def _defect_sublattice_fit(
    p_lat: Any,
    p_mat: np.ndarray,
    p_frac: np.ndarray,
    p_vol: float,
    q_mat: np.ndarray,
    q_frac: np.ndarray,
    q_vol: float,
    mult: int,
    *,
    max_defects: int,
) -> bool:
    """Return True if ``q`` embeds into an integer supercell of ``p`` with <= ``max_defects`` point defects.

    Uses the linear-algebraic embedding identity ``q_in_p = q_frac @ M`` for
    supercell basis ``A_S = M @ A_P`` (``|det(M)| = mult``), so arbitrary 3D
    rotations, basis changes, and isotropic volume relaxations are handled
    directly via ``Lattice.find_all_mappings`` without materializing supercells.
    """
    from pymatgen.core import Lattice

    n_p = len(p_frac)
    n_s = n_p * mult
    n_q = len(q_frac)
    n_max = max(n_s, n_q)
    if abs(n_s - n_q) > max_defects:
        return False
    min_matched = n_max - max_defects
    if min_matched < 3 or (n_max - min_matched) / n_max > DEFECT_MAX_FRACTION + 1e-9:
        return False
    if p_vol <= 1e-6 or q_vol <= 1e-6:
        return False

    target_vol = p_vol * mult
    scale = (target_vol / q_vol) ** (1.0 / 3.0)
    q_lat_scaled = Lattice(q_mat * scale)
    site_scale = (target_vol / n_s) ** (1.0 / 3.0)
    d_tol_sq = (DEFECT_STOL * site_scale) ** 2
    rms_cap = DEFECT_RMS_TOL * site_scale

    try:
        mappings = p_lat.find_all_mappings(
            q_lat_scaled,
            ltol=DEFECT_LTOL,
            atol=DEFECT_ANGLE_TOL,
            skip_rotation_matrix=True,
        )
    except Exception:
        return False

    n_anchors = min(n_q, max_defects + 1)
    checked = 0
    for _latt, _, scale_m in mappings:
        if abs(abs(float(np.linalg.det(scale_m))) - mult) >= 0.5:
            continue
        checked += 1
        if checked > DEFECT_MAX_LATTICE_MAPS:
            break
        m_int = np.rint(scale_m).astype(np.int64)
        try:
            m_inv = np.linalg.inv(m_int.astype(np.float64))
        except np.linalg.LinAlgError:
            continue
        q_in_p = q_frac @ m_int  # (n_q, 3) in primitive parent fractional coords
        for ai in range(n_anchors):
            qa = q_in_p[ai]
            for pj in range(n_p):
                q_sh = q_in_p + (p_frac[pj] - qa)[None, :]
                df = q_sh[:, None, :] - p_frac[None, :, :]
                df -= np.rint(df)
                cart = df @ p_mat
                dist2 = np.einsum("ijk,ijk->ij", cart, cart)
                best_p = np.argmin(dist2, axis=1)
                best_d2 = dist2[np.arange(n_q), best_p]
                good_mask = best_d2 <= d_tol_sq
                if int(np.sum(good_mask)) < min_matched:
                    continue
                best_matched_d2 = np.sort(best_d2[good_mask])[:min_matched]
                if math.sqrt(float(np.mean(best_matched_d2))) > rms_cap:
                    continue
                # Verify matched query sites map to distinct supercell sites.
                good_idx = np.flatnonzero(good_mask)
                l_int = np.rint(q_sh[good_idx] - p_frac[best_p[good_idx]])
                cell_frac = np.mod(l_int @ m_inv + 1e-6, 1.0)
                keys = set()
                for ik, bp in enumerate(best_p[good_idx]):
                    cf = np.rint(cell_frac[ik] * mult).astype(int) % mult
                    keys.add((int(bp), int(cf[0]), int(cf[1]), int(cf[2])))
                if len(keys) >= min_matched:
                    return True
    return False


def _match_items_local(
    items: list[tuple[dict[str, Any] | None, np.ndarray | None, str | None]],
    train_reps: dict[int, tuple[list[dict[str, Any]], np.ndarray]],
    train_af_anon: frozenset[str] | set[str],
) -> list[tuple[bool, bool, str | None]]:
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure

    sm_ex = StructureMatcher(
        ltol=DEFAULT_LTOL,
        stol=DEFAULT_STOL,
        angle_tol=DEFAULT_ANGLE_TOL,
        primitive_cell=False,
        scale=True,
        attempt_supercell=False,
    )
    sm_sc = StructureMatcher(
        ltol=DEFAULT_LTOL,
        stol=DEFAULT_STOL,
        angle_tol=DEFAULT_ANGLE_TOL,
        primitive_cell=False,
        scale=True,
        attempt_supercell=True,
    )
    rep_cache: dict[int, dict[int, tuple[Any, float]]] = defaultdict(dict)
    rep_geom_cache: dict[int, dict[int, tuple[Any, np.ndarray, np.ndarray, float, float]]] = defaultdict(dict)

    def get_rep(rn: int, ci: int) -> tuple[Any, float]:
        cached = rep_cache[rn].get(ci)
        if cached is None:
            c = train_reps[rn][0][ci]
            st = Structure(c["matrix"], ["H"] * rn, c["frac"])
            cached = (st, lattice_aspect_ratio(st))
            rep_cache[rn][ci] = cached
        return cached

    def get_rep_geom(rn: int, ci: int) -> tuple[Any, np.ndarray, np.ndarray, float, float]:
        cached = rep_geom_cache[rn].get(ci)
        if cached is None:
            rep_st, r_ar = get_rep(rn, ci)
            p_mat = np.asarray(rep_st.lattice.matrix, dtype=np.float64)
            p_frac = np.mod(np.asarray(rep_st.frac_coords, dtype=np.float64), 1.0)
            cached = (rep_st.lattice, p_mat, p_frac, float(rep_st.volume), r_ar)
            rep_geom_cache[rn][ci] = cached
        return cached

    out: list[tuple[bool, bool, str | None]] = []
    for hp, fp_inv, afa in items:
        seen_af = bool(afa is not None and afa in train_af_anon)
        if hp is None or fp_inv is None:
            out.append((seen_af, False, f"af_{afa}" if seen_af else None))
            continue
        n = int(hp["n"])
        try:
            q = Structure(hp["matrix"], ["H"] * n, hp["frac"])
        except Exception:
            out.append((seen_af, False, f"af_{afa}" if seen_af else None))
            continue

        def fit_same_n(st_q: Any, nq: int) -> str | None:
            entry = train_reps.get(nq)
            if not entry:
                return None
            rhp, rfp = entry
            if len(rhp) <= SMALL_GROUP_EXACT_LIMIT:
                cands = range(len(rhp))
            else:
                dists = np.linalg.norm(rfp - fp_inv[None, :], axis=1)
                cands = [
                    int(ci)
                    for ci in np.argsort(dists)[:EXACT_MATCH_TOPK]
                    if float(dists[ci]) <= EXACT_MATCH_FP_RADIUS
                ]
            q_ar = lattice_aspect_ratio(st_q)
            for ci in cands:
                rep_st, r_ar = get_rep(nq, int(ci))
                if (
                    max(q_ar, r_ar) > MAX_ASPECT_RATIO_FOR_SUPERCELL
                    and abs(q_ar - r_ar) / max(q_ar, r_ar) > MAX_ASPECT_REL_DIFF
                ):
                    continue
                try:
                    if sm_ex.fit(rep_st, st_q):
                        return f"tr_{nq}_{ci}"
                except Exception:
                    continue
            return None

        rid = fit_same_n(q, n)
        if rid is None:
            try:
                sp45 = q.get_primitive_structure(tolerance=FALLBACK_PRIM_TOL)
                if 0 < len(sp45) < n:
                    rid = fit_same_n(sp45, len(sp45))
            except Exception:
                pass
        if rid is None and n >= 2 and lattice_aspect_ratio(q) <= MAX_ASPECT_RATIO_FOR_SUPERCELL:
            for mult in SUPERCELL_DIVISORS:
                if n % mult != 0:
                    continue
                rn = n // mult
                entry = train_reps.get(rn)
                if not entry:
                    continue
                rhp, rfp = entry
                if len(rhp) <= SMALL_GROUP_SUPERCELL_LIMIT:
                    cands = range(len(rhp))
                else:
                    dists = np.linalg.norm(rfp - fp_inv[None, :], axis=1)
                    cands = [
                        int(ci)
                        for ci in np.argsort(dists)[:SUPERCELL_MATCH_TOPK]
                        if float(dists[ci]) <= SUPERCELL_MATCH_FP_RADIUS
                    ]
                for ci in cands:
                    rep_st, r_ar = get_rep(rn, int(ci))
                    if r_ar > MAX_ASPECT_RATIO_FOR_SUPERCELL:
                        continue
                    try:
                        if sm_sc.fit(rep_st, q):
                            rid = f"sc_{rn}_{ci}"
                            break
                    except Exception:
                        continue
                if rid is not None:
                    break
        if (
            rid is None
            and not seen_af
            and n >= DEFECT_MIN_ATOMS
            and lattice_aspect_ratio(q) <= MAX_ASPECT_RATIO_FOR_SUPERCELL
        ):
            q_mat = np.asarray(q.lattice.matrix, dtype=np.float64)
            q_frac = np.mod(np.asarray(q.frac_coords, dtype=np.float64), 1.0)
            q_vol = float(q.volume)
            for delta in DEFECT_DELTAS:
                n_s = n + delta
                if n_s < 4 or n_s > 24:
                    continue
                n_max = max(n_s, n)
                k_def = abs(delta) if delta != 0 else 1
                if k_def > DEFECT_MAX_SITES or k_def / n_max > DEFECT_MAX_FRACTION + 1e-9:
                    continue
                for rn in range(1, n_s + 1):
                    if n_s % rn != 0:
                        continue
                    mult = n_s // rn
                    if mult > DEFECT_MAX_SUPERCELL_MULT:
                        continue
                    entry = train_reps.get(rn)
                    if not entry:
                        continue
                    rhp, rfp = entry
                    if len(rhp) <= DEFECT_MATCH_TOPK:
                        cands = range(len(rhp))
                    else:
                        dists = np.linalg.norm(rfp - fp_inv[None, :], axis=1)
                        cands = [
                            int(ci)
                            for ci in np.argsort(dists)[:DEFECT_MATCH_TOPK]
                            if float(dists[ci]) <= DEFECT_MATCH_FP_RADIUS
                        ]
                    for ci in cands:
                        p_lat, p_mat, p_frac, p_vol, r_ar = get_rep_geom(rn, int(ci))
                        if r_ar > MAX_ASPECT_RATIO_FOR_SUPERCELL:
                            continue
                        if _defect_sublattice_fit(
                            p_lat, p_mat, p_frac, p_vol,
                            q_mat, q_frac, q_vol, mult,
                            max_defects=k_def,
                        ):
                            rid = f"def_{rn}_{ci}"
                            break
                    if rid is not None:
                        break
                if rid is not None:
                    break
        matched_id = rid if rid is not None else (f"af_{afa}" if seen_af else None)
        out.append((seen_af, rid is not None, matched_id))
    return out


def _match_worker_chunk(
    items: list[tuple[dict[str, Any] | None, np.ndarray | None, str | None]],
) -> list[tuple[bool, bool, str | None]]:
    assert _WORKER_TRAIN_REPS is not None and _WORKER_TRAIN_AF_ANON is not None
    return _match_items_local(items, _WORKER_TRAIN_REPS, _WORKER_TRAIN_AF_ANON)


def match_against_train_prototypes(
    items: list[tuple[dict[str, Any] | None, np.ndarray | None, str | None]],
    train_hprim_reps: dict[int, tuple[list[dict[str, Any]], np.ndarray]],
    train_af_anon01: Iterable[str],
    *,
    max_workers: int | None = None,
) -> list[tuple[bool, bool, str | None]]:
    """Match candidate ``(hprim, scale_inv_sfp, af_anon01)`` tuples vs ``train``.

    Returns ``(seen_af_anon01, seen_hprim_sm, matched_id)`` per item in exact
    input order.
    """
    if not items:
        return []
    af_set = frozenset(train_af_anon01)
    workers = _resolve_workers(max_workers)
    ctx = _safe_mp_context() if (workers > 1 and len(items) >= 64) else None
    if ctx is None:
        return _match_items_local(items, train_hprim_reps, af_set)
    _limit_blas_threads()
    global _WORKER_TRAIN_REPS, _WORKER_TRAIN_AF_ANON
    _WORKER_TRAIN_REPS = train_hprim_reps
    _WORKER_TRAIN_AF_ANON = af_set
    chunk_size = max(8, (len(items) + workers * 2 - 1) // (workers * 2))
    chunks = [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]
    results: list[tuple[bool, bool, str | None]] = []
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_featurize_worker_init,
    ) as pool:
        for part in pool.map(_match_worker_chunk, chunks):
            results.extend(part)
    return results


def _read_cifs_from_csv(csv_path: str | Path) -> list[str]:
    cifs: list[str] = []
    with open(csv_path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if "cif" not in (reader.fieldnames or []):
            raise ValueError(f"CSV missing required 'cif' column: {csv_path}")
        for row in reader:
            cifs.append(str(row.get("cif") or ""))
    return cifs


def _featurize_csv(csv_path: str | Path, workers: int) -> list[dict[str, Any]]:
    cifs = _read_cifs_from_csv(csv_path)
    ctx = _safe_mp_context() if (workers > 1 and len(cifs) >= 64) else None
    if ctx is None:
        return _featurize_cif_chunk(cifs)
    _limit_blas_threads()
    chunk_size = max(32, (len(cifs) + workers * 4 - 1) // (workers * 4))
    chunks = [cifs[i:i + chunk_size] for i in range(0, len(cifs), chunk_size)]
    out: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=ctx, initializer=_featurize_worker_init
    ) as pool:
        for part in pool.map(_featurize_cif_chunk, chunks):
            out.extend(part)
    return out


def _standardize_split(
    feats: list[dict[str, Any]],
    c_mean: np.ndarray,
    c_std: np.ndarray,
    s_mean: np.ndarray,
    s_std: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(feats)
    cf = np.zeros((n, len(c_mean)), dtype=np.float32)
    sf = np.zeros((n, len(s_mean)), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    for i, f in enumerate(feats):
        if f["cfp"] is not None and f["sfp"] is not None:
            cf[i] = (f["cfp"] - c_mean) / c_std
            sf[i] = (f["sfp"] - s_mean) / s_std
            valid[i] = True
    return cf, sf, valid


def _compact_meta(feats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "zs": list(f["zs"]),
            "sg_01": int(f["sg01"]),
            "arity": int(f["arity"]),
            "n_atoms": int(f["n_atoms"]),
        }
        for f in feats
    ]


def build_coverage_cache(
    train_csv: str | Path,
    val_csv: str | Path,
    test_csv: str | Path,
    *,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Precompute MP-20 prototype banks and train-standardized fingerprint pools."""
    _limit_blas_threads()
    workers = _resolve_workers(max_workers)
    tr_feats = _featurize_csv(train_csv, workers)
    va_feats = _featurize_csv(val_csv, workers)
    te_feats = _featurize_csv(test_csv, workers)

    tr_cf_raw = [f["cfp"] for f in tr_feats if f["cfp"] is not None]
    tr_sf_raw = [f["sfp"] for f in tr_feats if f["sfp"] is not None]
    if not tr_cf_raw or not tr_sf_raw:
        raise RuntimeError("training split produced zero valid fingerprints")
    c_mat = np.vstack(tr_cf_raw).astype(np.float64)
    s_mat = np.vstack(tr_sf_raw).astype(np.float64)
    c_mean = c_mat.mean(axis=0)
    c_std = np.where(c_mat.std(axis=0) > 1e-8, c_mat.std(axis=0), 1.0)
    s_mean = s_mat.mean(axis=0)
    s_std = np.where(s_mat.std(axis=0) > 1e-8, s_mat.std(axis=0), 1.0)

    cf_tr, sf_tr, v_tr = _standardize_split(tr_feats, c_mean, c_std, s_mean, s_std)
    cf_va, sf_va, v_va = _standardize_split(va_feats, c_mean, c_std, s_mean, s_std)
    cf_te, sf_te, v_te = _standardize_split(te_feats, c_mean, c_std, s_mean, s_std)

    train_hprim_reps = cluster_train_hprim(
        [f["hp"] for f in tr_feats], sf_tr[:, SCALE_INV_IDX], v_tr, max_workers=workers
    )
    train_af_anon_01 = sorted(
        {str(f["af_anon01"]) for f in tr_feats if f["af_anon01"] is not None}
    )
    train_af_01 = sorted(
        {str(f["af01"]) for f in tr_feats if f["af01"] is not None}
    )
    return {
        "schema": CACHE_SCHEMA,
        "symprec": DEFAULT_SYMPREC,
        "prim_tol": DEFAULT_PRIM_TOL,
        "fallback_prim_tol": FALLBACK_PRIM_TOL,
        "scale_inv_idx": list(SCALE_INV_IDX),
        "c_mean": c_mean,
        "c_std": c_std,
        "s_mean": s_mean,
        "s_std": s_std,
        "train_hprim_reps": train_hprim_reps,
        "train_af_anon_01": tuple(train_af_anon_01),
        "train_af_01": tuple(train_af_01),
        "cf_va": cf_va,
        "sf_va": sf_va,
        "v_va": v_va,
        "cf_te": cf_te,
        "sf_te": sf_te,
        "v_te": v_te,
        "meta_val": _compact_meta(va_feats),
        "meta_test": _compact_meta(te_feats),
        "split_counts": {
            "train": len(tr_feats),
            "val": len(va_feats),
            "test": len(te_feats),
        },
        "train_hprim_rep_count": int(sum(len(v[0]) for v in train_hprim_reps.values())),
        "train_af_anon_01_count": len(train_af_anon_01),
        "valid_fp_counts": {
            "train": int(v_tr.sum()),
            "val": int(v_va.sum()),
            "test": int(v_te.sum()),
        },
    }
