"""Grader-owned binary protocol for CSR LP inputs and primal/dual outputs."""

from __future__ import annotations

import os
import stat
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse


# Versioned LP transport; numerical coefficients and seed derivations are independent of the header.
INPUT_MAGIC = b"LPIN001\0"
OUTPUT_MAGIC = b"LPOU001\0"
INPUT_HEADER = struct.Struct("<8sIIQQQddQ")
OUTPUT_HEADER = struct.Struct("<8sIIQQ")


@dataclass(frozen=True)
class LPInput:
    matrix: sparse.csr_matrix
    objective: np.ndarray
    constraint_lower: np.ndarray
    constraint_upper: np.ndarray
    variable_lower: np.ndarray
    variable_upper: np.ndarray


@dataclass(frozen=True)
class CandidateOutput:
    primal: np.ndarray
    dual: np.ndarray
    reduced_cost: np.ndarray
    diagnostic_status: int


def _float_vector(name: str, value: Any, size: int, *, allow_infinite: bool) -> np.ndarray:
    array = np.asarray(value, dtype="<f8")
    if array.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},)")
    if np.any(np.isnan(array)) or (not allow_infinite and not np.all(np.isfinite(array))):
        raise ValueError(f"{name} contains a prohibited non-finite value")
    return np.ascontiguousarray(array)


def normalize(instance: LPInput) -> LPInput:
    matrix = sparse.csr_matrix(instance.matrix, dtype="<f8")
    matrix.sum_duplicates()
    matrix.sort_indices()
    m, n = matrix.shape
    if m <= 0 or n <= 0 or matrix.nnz <= 0:
        raise ValueError("LP matrix dimensions and nonzero count must be positive")
    if matrix.nnz > np.iinfo(np.int32).max or max(m, n) > np.iinfo(np.int32).max:
        raise ValueError("LP exceeds the v1 int32 sparse-index protocol")
    if not np.all(np.isfinite(matrix.data)):
        raise ValueError("LP matrix must contain finite values")
    matrix.indptr = np.asarray(matrix.indptr, dtype="<i4")
    matrix.indices = np.asarray(matrix.indices, dtype="<i4")
    return LPInput(
        matrix=matrix,
        objective=_float_vector("objective", instance.objective, n, allow_infinite=False),
        constraint_lower=_float_vector(
            "constraint_lower", instance.constraint_lower, m, allow_infinite=True
        ),
        constraint_upper=_float_vector(
            "constraint_upper", instance.constraint_upper, m, allow_infinite=True
        ),
        variable_lower=_float_vector(
            "variable_lower", instance.variable_lower, n, allow_infinite=True
        ),
        variable_upper=_float_vector(
            "variable_upper", instance.variable_upper, n, allow_infinite=True
        ),
    )


def write_input(
    path: Path,
    instance: LPInput,
    *,
    target: float,
    wall_cap_seconds: float,
    algorithm_seed: int,
    magic: bytes = INPUT_MAGIC,
) -> None:
    if len(magic) != 8:
        raise ValueError("input transport magic must contain eight bytes")
    normalized = normalize(instance)
    m, n = normalized.matrix.shape
    if not np.isfinite(target) or target <= 0.0:
        raise ValueError("target must be finite and positive")
    if not np.isfinite(wall_cap_seconds) or wall_cap_seconds <= 6.0:
        raise ValueError("wall cap must be finite and exceed the adapter reserve")
    if not 0 <= algorithm_seed <= np.iinfo(np.uint64).max:
        raise ValueError("algorithm seed must be uint64")
    with path.open("xb") as stream:
        stream.write(
            INPUT_HEADER.pack(
                magic,
                1,
                0,
                m,
                n,
                normalized.matrix.nnz,
                target,
                wall_cap_seconds,
                algorithm_seed,
            )
        )
        for array in (
            normalized.matrix.indptr,
            normalized.matrix.indices,
            normalized.matrix.data,
            normalized.objective,
            normalized.constraint_lower,
            normalized.constraint_upper,
            normalized.variable_lower,
            normalized.variable_upper,
        ):
            stream.write(memoryview(np.ascontiguousarray(array)).cast("B"))
        stream.flush()
        os.fsync(stream.fileno())
    path.chmod(0o444)


def read_output(
    path: Path, *, variables: int, constraints: int, magic: bytes = OUTPUT_MAGIC,
) -> CandidateOutput:
    metadata = path.lstat()
    if not stat.S_ISREG(metadata.st_mode) or path.is_symlink():
        raise ValueError("candidate output must be a regular non-symlink file")
    expected = OUTPUT_HEADER.size + 8 * (2 * variables + constraints)
    if metadata.st_size != expected:
        raise ValueError(f"candidate output has {metadata.st_size} bytes, expected {expected}")
    payload = path.read_bytes()
    actual_magic, version, diagnostic_status, n, m = OUTPUT_HEADER.unpack_from(payload)
    if actual_magic != magic or version != 1 or n != variables or m != constraints:
        raise ValueError("candidate output header is invalid")
    values = np.frombuffer(payload, dtype="<f8", offset=OUTPUT_HEADER.size).copy()
    if not np.all(np.isfinite(values)):
        raise ValueError("candidate output contains NaN or infinity")
    return CandidateOutput(
        primal=values[:variables],
        dual=values[variables : variables + constraints],
        reduced_cost=values[variables + constraints :],
        diagnostic_status=int(diagnostic_status),
    )
