"""Pin Rosenbrock generation and oracle arithmetic to NumPy's x86 baseline."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from typing import TypedDict

POLICY_ID = "rosen-numpy-baseline-v1"
NUMPY_VERSION = "2.2.6"
CPU_BASELINE = ("SSE", "SSE2", "SSE3")
DISABLED_TARGETS = (
    "AVX", "AVX2", "AVX512CD", "AVX512F", "AVX512_CLX", "AVX512_CNL",
    "AVX512_ICL", "AVX512_KNL", "AVX512_KNM", "AVX512_SKX", "AVX512_SPR",
    "F16C", "FMA3", "POPCNT", "SSE41", "SSE42", "SSSE3",
)
DISABLE_CPU_FEATURES = ",".join(DISABLED_TARGETS)
_BASELINE_TARGET = "baseline(" + " ".join(CPU_BASELINE) + ")"


class NumpyPolicy(TypedDict):
    policy_id: str
    numpy_version: str
    cpu_baseline: list[str]
    disable_cpu_features: str
    source_sha256: str


class NumpyRuntime(TypedDict):
    policy: NumpyPolicy
    numpy_version: str
    disable_cpu_features: str
    cpu_baseline: list[str]
    cpu_dispatch: list[str]
    cpu_features: dict[str, bool]
    float64_ufunc_dispatch: dict[str, str]
    machine: str
    libc_name: str
    libc_version: str


def policy_identity() -> NumpyPolicy:
    return {
        "policy_id": POLICY_ID,
        "numpy_version": NUMPY_VERSION,
        "cpu_baseline": list(CPU_BASELINE),
        "disable_cpu_features": DISABLE_CPU_FEATURES,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def validate_numpy_runtime(runtime: NumpyRuntime) -> None:
    """Reject a runtime record that permits optional compiled NumPy targets."""
    if runtime["policy"] != policy_identity():
        raise ValueError("Rosenbrock NumPy policy identity differs")
    if runtime["numpy_version"] != NUMPY_VERSION:
        raise ValueError("Rosenbrock NumPy version differs")
    if runtime["disable_cpu_features"] != DISABLE_CPU_FEATURES:
        raise ValueError("Rosenbrock NumPy startup mask differs")
    if (
        runtime["machine"] != "x86_64"
        or tuple(runtime["cpu_baseline"]) != CPU_BASELINE
    ):
        raise ValueError("Rosenbrock NumPy compiled baseline differs")
    optional = set(runtime["cpu_dispatch"]) - set(CPU_BASELINE)
    if not optional <= set(DISABLED_TARGETS):
        raise ValueError("Rosenbrock NumPy has an unmasked compiled target")
    if any(runtime["cpu_features"].get(target) is not False for target in optional):
        raise ValueError("Rosenbrock NumPy optional compiled dispatch is enabled")
    if any(runtime["cpu_features"].get(target) is not True for target in CPU_BASELINE):
        raise ValueError("Rosenbrock NumPy baseline is unavailable")
    expected = {name: _BASELINE_TARGET for name in ("log", "exp", "sqrt")}
    if runtime["float64_ufunc_dispatch"] != expected:
        raise ValueError("Rosenbrock NumPy effective arithmetic dispatch differs")


def enforce_numpy_policy() -> NumpyRuntime:
    """Set the startup mask before NumPy imports, then inspect effective targets.

    An already imported NumPy must satisfy the same policy. Changing its
    environment variable cannot reinitialize its selected arithmetic functions.
    """
    if (
        "numpy" in sys.modules
        and os.environ.get("NPY_DISABLE_CPU_FEATURES") != DISABLE_CPU_FEATURES
    ):
        raise RuntimeError("Rosenbrock NumPy policy must be established before importing NumPy")
    os.environ["NPY_DISABLE_CPU_FEATURES"] = DISABLE_CPU_FEATURES

    import numpy as np
    from numpy._core import _multiarray_umath
    from numpy.lib.introspect import opt_func_info

    dispatch = opt_func_info(func_name="(log|exp|sqrt)")
    libc_name, libc_version = platform.libc_ver()
    runtime: NumpyRuntime = {
        "policy": policy_identity(),
        "numpy_version": np.__version__,
        "disable_cpu_features": os.environ["NPY_DISABLE_CPU_FEATURES"],
        "cpu_baseline": list(_multiarray_umath.__cpu_baseline__),
        "cpu_dispatch": list(_multiarray_umath.__cpu_dispatch__),
        "cpu_features": {
            name: bool(enabled)
            for name, enabled in _multiarray_umath.__cpu_features__.items()
        },
        "float64_ufunc_dispatch": {
            "log": dispatch["log"]["dd"]["current"],
            "exp": dispatch["exp"]["dd"]["current"],
            "sqrt": dispatch["sqrt"]["dd"]["current"],
        },
        "machine": platform.machine(),
        "libc_name": libc_name,
        "libc_version": libc_version,
    }
    validate_numpy_runtime(runtime)
    return runtime


if __name__ == "__main__":
    print(json.dumps(enforce_numpy_policy(), sort_keys=True))
