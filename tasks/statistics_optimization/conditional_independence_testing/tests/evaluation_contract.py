"""Scientific protocol bindings independent of release receipts and image tags."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import hidden_generator
import metrics
import sys
sys.path.insert(0, "/opt/task_infra")
try:
    import metadata
except ModuleNotFoundError:
    from climb_bench import metadata

NUMERIC_ENVIRONMENT = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OPENBLAS_CORETYPE": "Haswell",
    "NPY_DISABLE_CPU_FEATURES": "AVX512F,AVX2,FMA3",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample_sizes() -> dict[str, int]:
    reps = hidden_generator.FINAL_NULL_REPS_PER_STRATUM
    sizes = {"pooled": len(hidden_generator.FORMAL_STRATA) * reps}
    for family in hidden_generator.FORMAL_STRATA:
        for group in hidden_generator.validity_groups(family):
            sizes[group] = sizes.get(group, 0) + reps
    return dict(sorted(sizes.items()))


def validate_contract(tests: Path) -> None:
    profile = json.loads((tests / "validity_reference.json").read_text())
    sizes = sample_sizes()
    checks = len(sizes) * (len(metrics.P_VALUE_GRID) + 1)
    expected = {
        f"{group}@@{q:.3f}": metrics.closed_form_uniform_allowance(n, q, checks)
        for group, n in sizes.items()
        for q in metrics.P_VALUE_GRID
    }
    actual = profile.get("allowances", {})
    if (
        profile.get("schema_version") != 3
        or profile.get("contract") != "bonferroni_binomial_superuniformity_screen"
        or profile.get("generator_revision_sha256")
        != sha256(tests / "hidden_generator.py")
        or profile.get("sample_sizes") != sizes
        or profile.get("familywise_error") != metrics.FAMILYWISE_ERROR
        or profile.get("p_value_grid") != list(metrics.P_VALUE_GRID)
        or profile.get("simultaneous_checks") != checks
        or set(actual) != set(expected)
        or any(
            not math.isclose(actual[k], v, rel_tol=0, abs_tol=1e-15)
            for k, v in expected.items()
        )
    ):
        raise ValueError(
            "null-screen contract does not match the frozen scientific protocol"
        )
    if sha256(tests / "hidden_generator.py") != sha256(tests / "_handout/simulator.py"):
        raise ValueError("public and private generator families differ")


def protocol_binding(tests: Path, spec: dict) -> dict:
    names = [
        "evaluator.py",
        "evaluation_contract.py",
        "metrics.py",
        "contract.py",
        "conditional_generator.py",
        "hidden_generator.py",
        "final_panel.py",
        "validity_reference.json",
        "verify.py",
        "loop_test_cli.py",
        "test.sh",
        "reference_artifacts.py",
    ]
    names += [
        str(p.relative_to(tests)) for p in sorted((tests / "pipeline").glob("*.py"))
    ]
    names += [
        str(p.relative_to(tests))
        for p in sorted((tests / "_handout").iterdir())
        if p.is_file()
    ]
    value = {
        "files": {**{name: sha256(tests / name) for name in names},
                  "infra/metadata.py": sha256(Path(metadata.__file__))},
        "time_limit_sec": spec["time_limit_sec"],
        "metric": spec["metric"],
        "execution": spec["execution"],
        "numeric_environment": NUMERIC_ENVIRONMENT,
    }
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return {**value, "sha256": hashlib.sha256(encoded).hexdigest()}
