"""Fail-closed loader for a versioned private Problem-7 generator."""

from __future__ import annotations

import hashlib
import hmac
import importlib.util
import json
import os
from pathlib import Path

EXPECTED_SCIENTIFIC_LEVEL = 3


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
        path = Path(__file__).with_name("production_generator.py")
    else:
        raise RuntimeError("private hidden-family generator is not configured")
    spec = importlib.util.spec_from_file_location(
        "frontierstats_p7_private_generator", path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load private hidden-family generator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    required = (
        "PANEL_VERSION",
        "COUNT_CONTRACT_REVISION",
        "SCIENTIFIC_LEVEL",
        "REFERENCE_BOUNDS_SOURCE",
        "FAMILY_DEFINITIONS",
        "FAMILY_DEFINITION_SHA256",
        "HIDDEN_FAMILY_COUNT",
        "STRATA",
        "SCALES",
        "SEARCH_BUDGETS",
        "SCREEN_REPS_PER_STRATUM",
        "FINAL_REPS_PER_STRATUM",
        "REFERENCE_REPS_PER_STRATUM",
        "PAPER_REPETITIONS",
        "iter_suite",
        "screen_suite",
        "confirm_suite",
        "stability_suite",
        "loop_test_suite",
        "panel_fingerprint",
    )
    if any(not hasattr(module, name) for name in required):
        raise RuntimeError("private generator does not satisfy the task contract")
    if int(module.SCIENTIFIC_LEVEL) != EXPECTED_SCIENTIFIC_LEVEL:
        raise RuntimeError("private generator scientific level mismatch")
    if (
        module.COUNT_CONTRACT_REVISION != "half-core-paper-er480-v1"
        or int(module.SCREEN_REPS_PER_STRATUM) != 108
        or int(module.FINAL_REPS_PER_STRATUM) != 648
        or int(module.REFERENCE_REPS_PER_STRATUM) != 1944
        or module.PAPER_REPETITIONS
        != {"essc_er_null": 480, "essc_single_community": 180}
    ):
        raise RuntimeError(
            "private generator does not satisfy the two-stage replicate contract"
        )
    expected_budgets = (4,)
    if (
        len(tuple(module.SCALES)) != 3
        or tuple(module.SEARCH_BUDGETS) != expected_budgets
    ):
        raise RuntimeError("private generator must use the preregistered fixed budget")
    definitions = tuple(module.FAMILY_DEFINITIONS)
    expected_count = {1: 9, 2: 12, 3: 17}[EXPECTED_SCIENTIFIC_LEVEL]
    if len(definitions) != expected_count or len(definitions) != int(
        module.HIDDEN_FAMILY_COUNT
    ):
        raise RuntimeError("private generator scope-cell count mismatch")
    if any(
        not isinstance(item, dict)
        or not {"family_id", "stratum", "background", "plant", "variant"} <= item.keys()
        for item in definitions
    ):
        raise RuntimeError("private family manifest has invalid records")
    identifiers = [str(item["family_id"]) for item in definitions]
    if len(set(identifiers)) != len(identifiers):
        raise RuntimeError("private family manifest contains duplicate identifiers")
    if {str(item["stratum"]) for item in definitions} != set(module.STRATA):
        raise RuntimeError("private family manifest does not cover every stratum")
    allowed_backgrounds = {
        1: {"er"},
        2: {"expected_degree", "dcbm"},
        3: {"expected_degree", "dcbm", "er"},
    }[EXPECTED_SCIENTIFIC_LEVEL]
    allowed_plants = {
        1: {"null", "dense"},
        2: {"null", "dense", "clique"},
        3: {"null", "dense", "clique", "shifted_block"},
    }[EXPECTED_SCIENTIFIC_LEVEL]
    if {str(item["background"]) for item in definitions} - allowed_backgrounds:
        raise RuntimeError("private generator contains an out-of-scope background")
    if {str(item["plant"]) for item in definitions} - allowed_plants:
        raise RuntimeError(
            "private generator contains an out-of-scope support geometry"
        )
    digest = hashlib.sha256(
        json.dumps(definitions, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if digest != module.FAMILY_DEFINITION_SHA256:
        raise RuntimeError("private family manifest digest mismatch")
    if configured and module.REFERENCE_BOUNDS_SOURCE != "fixed_nominal_contract":
        raise RuntimeError(
            "production validity policy must use the fixed nominal contract"
        )
    return module


_MODULE = _load()
for _NAME in dir(_MODULE):
    if not _NAME.startswith("_"):
        globals()[_NAME] = getattr(_MODULE, _NAME)
