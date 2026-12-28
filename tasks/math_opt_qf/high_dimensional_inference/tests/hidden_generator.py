"""Load and validate the versioned grader-side production DGP."""

from __future__ import annotations

import hashlib
import hmac
import importlib.util
import json
import os
from pathlib import Path

EXPECTED_SCIENTIFIC_LEVEL = 3
EXPECTED_MAR_PROPENSITY_FLOOR = 0.35
EXPECTED_FINITE_MOMENT_ORDER = 4.25
EXPECTED_TAIL_CLASSES = (
    "student_t_df_5_5",
    "student_t_df_7",
    "symmetric_pareto_shape_5_5",
    "skew_t_df_5_5",
)
EXPECTED_LOCAL_FIXTURE_SHA256 = "0bf2b897485ef31bab1a819008864863f58a65cdd566cacac284ec122f348a0a"


def _expected_private_sha256() -> str:
    expected = os.environ.get("TASK_PRIVATE_GENERATOR_SHA256", "").strip()
    configured_file = os.environ.get("TASK_PRIVATE_GENERATOR_SHA256_FILE")
    if not expected and configured_file:
        path = Path(configured_file)
        if not path.is_absolute() or not path.is_file():
            raise RuntimeError("private generator SHA256 file is unavailable")
        expected = path.read_text(encoding="ascii").strip()
    if len(expected) != 64 or any(
        character not in "0123456789abcdef" for character in expected
    ):
        raise RuntimeError("private generator SHA256 is not configured")
    return expected


def _load():
    configured = os.environ.get("TASK_PRIVATE_GENERATOR_PATH")
    if configured:
        raw_path = Path(configured)
        if not raw_path.is_absolute():
            raise RuntimeError("configured private generator path must be absolute")
        path = raw_path.resolve()
        if not path.is_file():
            raise RuntimeError("configured private generator is unavailable")
        expected = _expected_private_sha256()
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if not hmac.compare_digest(actual, expected):
            raise RuntimeError("private generator revision mismatch")
    elif os.environ.get("TASK_UNSAFE_LOCAL_RUN") == "1":
        path = Path(__file__).with_name("production_generator.py").resolve()
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != EXPECTED_LOCAL_FIXTURE_SHA256
        ):
            raise RuntimeError("local-review generator revision mismatch")
    else:
        raise RuntimeError("private hidden-family generator is not configured")
    spec = importlib.util.spec_from_file_location(
        "frontierstats_private_generator", path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load hidden-family generator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    required = (
        "PANEL_VERSION",
        "SCIENTIFIC_LEVEL",
        "REFERENCE_WIDTH_SOURCE",
        "REFERENCE_WIDTH_METHOD_VERSION",
        "HIDDEN_FAMILY_COUNT",
        "FAMILY_DEFINITIONS",
        "FAMILY_DEFINITION_SHA256",
        "STRATA",
        "SCALES",
        "TARGET_COUNT",
        "SIGNAL_BANDS",
        "N_RANGE",
        "P_RANGE",
        "SPARSITY_RANGE",
        "MODEL_FAMILIES",
        "DEPENDENCE_KINDS",
        "CONTRAST_SUPPORT_MAX",
        "MAR_PROPENSITY_FLOOR",
        "FINITE_MOMENT_ORDER",
        "TAIL_CLASSES",
        "SCREEN_REPS_PER_STRATUM",
        "FINAL_REPS_PER_STRATUM",
        "REFERENCE_REPS_PER_STRATUM",
        "iter_suite",
        "screen_suite",
        "confirm_suite",
        "stability_suite",
        "loop_test_suite",
        "panel_fingerprint",
        "validate_reference_generator_sha256",
    )
    if any(not hasattr(module, name) for name in required):
        raise RuntimeError("private generator does not satisfy the task contract")
    if int(module.SCIENTIFIC_LEVEL) != EXPECTED_SCIENTIFIC_LEVEL:
        raise RuntimeError("private generator scientific level mismatch")
    if int(module.HIDDEN_FAMILY_COUNT) != 32 or len(tuple(module.STRATA)) != 8:
        raise RuntimeError(
            "private generator must define exactly 32 families in eight strata"
        )
    definitions = tuple(module.FAMILY_DEFINITIONS)
    if len(definitions) != int(module.HIDDEN_FAMILY_COUNT):
        raise RuntimeError("private family manifest count mismatch")
    if any(
        not isinstance(item, dict)
        or not {"family_id", "stratum", "variant"} <= item.keys()
        for item in definitions
    ):
        raise RuntimeError("private family manifest has invalid records")
    identifiers = [str(item["family_id"]) for item in definitions]
    if len(set(identifiers)) != len(identifiers):
        raise RuntimeError("private family manifest contains duplicate identifiers")
    if {str(item["stratum"]) for item in definitions} != set(module.STRATA):
        raise RuntimeError("private family manifest does not cover every stratum")
    counts = {stratum: 0 for stratum in module.STRATA}
    variants = {stratum: set() for stratum in module.STRATA}
    for item in definitions:
        stratum = str(item["stratum"])
        counts[stratum] += 1
        variants[stratum].add(int(item["variant"]))
    if set(counts.values()) != {4} or any(
        value != {0, 1, 2, 3} for value in variants.values()
    ):
        raise RuntimeError("each private stratum must define four distinct variants")
    digest = hashlib.sha256(
        json.dumps(definitions, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if digest != module.FAMILY_DEFINITION_SHA256:
        raise RuntimeError("private family manifest digest mismatch")
    if tuple(module.SCALES) != ("small", "medium", "large") or tuple(
        module.SIGNAL_BANDS
    ) != ("below", "boundary", "above"):
        raise RuntimeError("private scale or signal-band manifest mismatch")
    if int(module.TARGET_COUNT) != 6 or int(module.CONTRAST_SUPPORT_MAX) != 3:
        raise RuntimeError("private contrast manifest mismatch")
    if (
        tuple(module.N_RANGE) != (100, 192)
        or tuple(module.P_RANGE) != (256, 500)
        or tuple(module.SPARSITY_RANGE) != (3, 15)
    ):
        raise RuntimeError("private n/p/s manifest mismatch")
    if tuple(module.MODEL_FAMILIES) != ("linear",) or tuple(
        module.DEPENDENCE_KINDS
    ) != ("iid",):
        raise RuntimeError("private model/dependence manifest mismatch")
    if (
        float(module.MAR_PROPENSITY_FLOOR) != EXPECTED_MAR_PROPENSITY_FLOOR
        or float(module.FINITE_MOMENT_ORDER) != EXPECTED_FINITE_MOMENT_ORDER
        or tuple(module.TAIL_CLASSES) != EXPECTED_TAIL_CLASSES
    ):
        raise RuntimeError("private missingness/tail manifest mismatch")
    if (
        int(module.SCREEN_REPS_PER_STRATUM) != 288
        or int(module.FINAL_REPS_PER_STRATUM) != 1440
        or int(module.REFERENCE_REPS_PER_STRATUM) != 5760
    ):
        raise RuntimeError("private generator does not satisfy the replicate contract")
    calibration_mode = os.environ.get("TASK_REFERENCE_WIDTH_CALIBRATION_MODE") == "1"
    if (
        configured
        and not calibration_mode
        and module.REFERENCE_WIDTH_SOURCE != "frozen_reference_method"
    ):
        raise RuntimeError(
            "production reference widths must come from the frozen reference method"
        )
    if (
        configured
        and not calibration_mode
        and module.REFERENCE_WIDTH_METHOD_VERSION != "debiased-lasso-bonferroni-v3"
    ):
        raise RuntimeError("production reference-width method version mismatch")
    return module


_MODULE = _load()
for _NAME in dir(_MODULE):
    if not _NAME.startswith("_"):
        globals()[_NAME] = getattr(_MODULE, _NAME)
