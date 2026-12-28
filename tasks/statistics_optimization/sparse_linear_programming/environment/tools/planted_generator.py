"""Fresh sparse LP generator prototype with planted primal-dual certificates."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Literal

import numpy as np
from scipy import sparse


Profile = Literal[
    "network_transport",
    "block_angular",
    "packing_covering",
    "ill_conditioned_degenerate",
]
PROFILES: tuple[Profile, ...] = (
    "network_transport",
    "block_angular",
    "packing_covering",
    "ill_conditioned_degenerate",
)


def _network_matrix(rng: np.random.Generator, m: int, n: int) -> sparse.csr_matrix:
    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []
    for column in range(n):
        tail = int(rng.integers(0, m))
        head = int(rng.integers(0, m - 1))
        if head >= tail:
            head += 1
        rows.extend((tail, head))
        cols.extend((column, column))
        values.extend((-1.0, 1.0))
    return sparse.csr_matrix((values, (rows, cols)), shape=(m, n))


def _block_matrix(
    rng: np.random.Generator,
    m: int,
    n: int,
    target_nnz: int | None,
) -> sparse.csr_matrix:
    blocks = 4
    row_edges = np.linspace(0, m, blocks + 1, dtype=int)
    col_edges = np.linspace(0, n, blocks + 1, dtype=int)
    local_area = sum(
        (row_edges[block + 1] - row_edges[block])
        * (col_edges[block + 1] - col_edges[block])
        for block in range(blocks)
    )
    local_budget = None if target_nnz is None else max(1, int(0.85 * target_nnz))
    local_density = 0.16 if local_budget is None else min(1.0, local_budget / local_area)
    diagonal_blocks: list[sparse.csr_matrix] = []
    for block in range(blocks):
        r0, r1 = row_edges[block], row_edges[block + 1]
        c0, c1 = col_edges[block], col_edges[block + 1]
        diagonal_blocks.append(
            sparse.random(
                r1 - r0,
                c1 - c0,
                density=local_density,
                format="csr",
                random_state=rng,
                data_rvs=lambda count: rng.normal(size=count),
            )
        )
    matrix = sparse.block_diag(diagonal_blocks, format="csr")
    linking = max(1, m // 10) if target_nnz is None else min(m, max(1, int(np.sqrt(target_nnz))))
    links_per_row = (
        max(2, n // 12)
        if target_nnz is None
        else min(n, max(2, int(0.15 * target_nnz / linking)))
    )
    link_rows = np.repeat(np.arange(linking, dtype=np.int64), links_per_row)
    link_columns = np.concatenate(
        [rng.choice(n, size=links_per_row, replace=False) for _ in range(linking)]
    )
    link_values = rng.normal(size=link_rows.size)
    links = sparse.csr_matrix((link_values, (link_rows, link_columns)), shape=(m, n))
    matrix = matrix + links
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    return matrix


def _random_matrix(
    rng: np.random.Generator,
    m: int,
    n: int,
    *,
    positive: bool,
    target_nnz: int | None,
) -> sparse.csr_matrix:
    density = 0.08 if target_nnz is None else min(1.0, target_nnz / (m * n))
    return sparse.random(
        m,
        n,
        density=density,
        format="csr",
        random_state=rng,
        data_rvs=(
            (lambda count: rng.uniform(0.05, 2.0, size=count))
            if positive
            else (lambda count: rng.normal(size=count))
        ),
    )


def _shear(size: int) -> sparse.csr_matrix:
    pairs = max(1, size // 12)
    idx = 2 * np.arange(pairs)
    diag = np.ones(size, dtype=np.float64)
    diag[idx + 1] = 1e-1
    return sparse.diags(diag, format="csr") + sparse.csr_matrix(
        (np.ones(pairs, dtype=np.float64), (idx + 1, idx)), shape=(size, size)
    )


def _matrix(
    rng: np.random.Generator,
    profile: Profile,
    m: int,
    n: int,
    target_nnz: int | None,
) -> sparse.csr_matrix:
    if profile == "network_transport":
        if target_nnz is not None and target_nnz != 2 * n:
            raise ValueError("network_transport requires target_nnz == 2 * columns")
        return _network_matrix(rng, m, n)
    if profile == "block_angular":
        return _block_matrix(rng, m, n, target_nnz)
    if profile == "packing_covering":
        return _random_matrix(rng, m, n, positive=True, target_nnz=target_nnz)
    base_budget = None if target_nnz is None else max(1, int(0.85 * target_nnz))
    base = _random_matrix(rng, m, n, positive=False, target_nnz=base_budget)
    # Mild non-diagonal row/column correlation so diagonal Ruiz scaling cannot erase conditioning.
    base = (_shear(m) @ base @ _shear(n).T).tocsr()
    # NumPy's AVX-512 power kernel and its scalar kernel differ by rounding.
    # Fixed scalar libm calls keep the same LP bytes on both worker types.
    exponents = rng.uniform(-5.0, 5.0, size=m)
    row_scale = np.fromiter((math.pow(10.0, float(x)) for x in exponents),
                            dtype=np.float64, count=m)
    base = sparse.diags(row_scale) @ base
    if m >= 2:
        base = sparse.vstack((base[:-1], base[-2] * (1.0 + 1e-8)), format="csr")
    return base.tocsr()


def generate(
    seed: int,
    profile: Profile,
    *,
    m: int = 32,
    n: int = 48,
    target_nnz: int | None = None,
) -> dict:
    if profile not in PROFILES:
        raise ValueError(f"unknown profile: {profile}")
    if m < 4 or n < 4:
        raise ValueError("pilot dimensions must both be at least four")
    if target_nnz is not None and not max(m, n) <= target_nnz <= m * n:
        raise ValueError("target_nnz must lie between max(m, n) and m*n")
    rng = np.random.default_rng(seed)
    matrix = _matrix(rng, profile, m, n, target_nnz)

    variable_lower = np.zeros(n, dtype=np.float64)
    variable_upper = np.ones(n, dtype=np.float64)
    variable_state = rng.integers(0, 3, size=n)
    primal = rng.uniform(0.15, 0.85, size=n)
    primal[variable_state == 0] = 0.0
    primal[variable_state == 2] = 1.0
    reduced_cost = np.zeros(n, dtype=np.float64)
    reduced_cost[variable_state == 0] = rng.uniform(0.05, 2.0, size=np.sum(variable_state == 0))
    reduced_cost[variable_state == 2] = -rng.uniform(0.05, 2.0, size=np.sum(variable_state == 2))
    if profile == "ill_conditioned_degenerate":
        reduced_cost[(variable_state != 1) & (rng.random(n) < 0.2)] = 0.0

    activity = np.asarray(matrix @ primal).reshape(-1)
    constraint_lower = np.full(m, -np.inf, dtype=np.float64)
    constraint_upper = np.full(m, np.inf, dtype=np.float64)
    dual = np.zeros(m, dtype=np.float64)
    row_form = rng.integers(0, 4, size=m)
    row_active = rng.random(m) < 0.5
    ranged_side = rng.random(m) < 0.5
    slack_lo = rng.uniform(0.2, 2.0, size=m)
    slack_hi = rng.uniform(0.2, 2.0, size=m)

    equality = row_form == 0
    lower_only = row_form == 1
    upper_only = row_form == 2
    ranged = row_form == 3

    lo_active = lower_only | (ranged & row_active & ranged_side)
    hi_active = upper_only | (ranged & row_active & ~ranged_side)
    has_lo = equality | lower_only | ranged
    has_hi = equality | upper_only | ranged
    constraint_lower[has_lo] = activity[has_lo] - np.where(equality | lo_active, 0.0, slack_lo)[has_lo]
    constraint_upper[has_hi] = activity[has_hi] + np.where(equality | hi_active, 0.0, slack_hi)[has_hi]
    dual[equality] = rng.normal(size=int(np.sum(equality)))
    dual[lo_active] = rng.uniform(0.05, 2.0, size=int(np.sum(lo_active)))
    dual[hi_active] = -rng.uniform(0.05, 2.0, size=int(np.sum(hi_active)))
    if profile == "ill_conditioned_degenerate":
        dual[(equality | ranged) & (rng.random(m) < 0.2)] = 0.0

    objective = np.asarray(matrix.T @ dual).reshape(-1) + reduced_cost
    return {
        "schema_version": 1,
        "seed": int(seed),
        "profile": profile,
        "matrix": matrix,
        "objective": objective,
        "constraint_lower": constraint_lower,
        "constraint_upper": constraint_upper,
        "variable_lower": variable_lower,
        "variable_upper": variable_upper,
        "certificate": {"primal": primal, "dual": dual, "reduced_cost": reduced_cost},
    }


def public_fingerprint(instance: dict) -> str:
    matrix = instance["matrix"].tocsr()
    digest = hashlib.sha256()
    digest.update(str(instance["schema_version"]).encode())
    digest.update(str(instance["profile"]).encode())
    for array in (matrix.indptr, matrix.indices, matrix.data):
        digest.update(np.asarray(array).tobytes())
    for key in (
        "objective",
        "constraint_lower",
        "constraint_upper",
        "variable_lower",
        "variable_upper",
    ):
        digest.update(np.asarray(instance[key], dtype=np.float64).tobytes())
    return digest.hexdigest()


def sanitized_manifest(instance: dict) -> dict[str, object]:
    matrix = instance["matrix"]
    return {
        "schema_version": instance["schema_version"],
        "profile": instance["profile"],
        "rows": int(matrix.shape[0]),
        "columns": int(matrix.shape[1]),
        "nonzeros": int(matrix.nnz),
        "instance_sha256": public_fingerprint(instance),
    }


def manifest_json(instance: dict) -> str:
    return json.dumps(sanitized_manifest(instance), sort_keys=True, separators=(",", ":"))
