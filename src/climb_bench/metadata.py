"""The current ladder metadata format, shared by authoring and grader readers.

``meta.yaml`` uses JSON syntax (a subset of YAML), so reading a reference does
not depend on an optional YAML package.  Each rung has the same eight fields.
``score`` preserves the observed value and its original signed source binding;
``eligible`` states whether that record qualifies under the current contract.
Only ``ladder/spec.json`` selects precomputed or live reference scoring.

``reference.path`` names the current source.  ``reference.source_definition``
describes the ORIGINAL source digest domain; it is not an assertion that a
renamed source has the same digest.  Original records and receipts are retained
through immutable ``evidence`` locators.  Runtime install mappings are separate
and must be verified by their task's source/protocol consumer.

External originals use a pinned private evaluation archive object.  Its path
contains the SHA-256 of the exact original bytes; the full dataset revision
fixes the stored object.  Reading metadata never downloads evidence.

``attributes`` contains only task-specific values consumed by a verifier or
signer, such as Lindblad's clear target or a receipt's protocol binding.  Full
historical metadata belongs at ``evidence.original``, not in this mapping.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re

SCHEMA_VERSION = 1
FIELDS = {
    "schema_version", "tier", "method", "metric", "reference", "score",
    "evidence", "attributes",
}
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_GIT_LOCATOR = re.compile(r"git:[0-9a-f]{40}:[^\x00\r\n]+\Z")
_HF_OBJECT_LOCATOR = re.compile(
    r"hf://datasets/Jakumetsu/the-climb-bench-eval@[0-9a-f]{40}"
    r"/archives/objects/[0-9a-f]{64}\Z"
)


class MetadataError(ValueError):
    """A current metadata record has an invalid shape or binding."""


def _mapping(value: object, keys: set[str], name: str) -> dict:
    if not isinstance(value, dict) or set(value) != keys:
        raise MetadataError(f"{name} must contain exactly {sorted(keys)}")
    return value


def _text(value: object, name: str, *, nullable: bool = False) -> None:
    if nullable and value is None:
        return
    if not isinstance(value, str) or not value.strip():
        raise MetadataError(f"{name} must be a nonempty string")


def _digest(value: object, name: str) -> None:
    if value is not None and (
        not isinstance(value, str) or _DIGEST.fullmatch(value) is None
    ):
        raise MetadataError(f"{name} must be a SHA-256 hex digest or null")


def _json_value(value: object, name: str) -> None:
    if value is None or isinstance(value, (str, bool)):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise MetadataError(f"{name} must contain finite numbers")
        return
    if isinstance(value, list):
        for item in value:
            _json_value(item, name)
        return
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        for item in value.values():
            _json_value(item, name)
        return
    raise MetadataError(f"{name} must contain JSON values")


def validate_metadata(
    metadata: dict, *, rung: str | None = None, mode: str | None = None,
) -> None:
    """Validate current metadata without executing or importing a task.

    A blocked record may still have an observed score.  A rerun record may
    retain audit measurements; mode never promotes those values to anchors.
    L4 bounds do not require empirical repeats or source/signature digests.
    """
    meta = _mapping(metadata, FIELDS, "metadata")
    if type(meta["schema_version"]) is not int or meta["schema_version"] != SCHEMA_VERSION:
        raise MetadataError(f"schema_version must be {SCHEMA_VERSION}")
    _text(meta["tier"], "tier")
    method = _mapping(meta["method"], {"name", "description", "provenance"}, "method")
    _text(method["name"], "method.name")
    _text(method["description"], "method.description")
    if not isinstance(method["provenance"], dict):
        raise MetadataError("method.provenance must be a mapping")
    metric = _mapping(meta["metric"], {"name", "direction"}, "metric")
    _text(metric["name"], "metric.name")
    if metric["direction"] not in {"lower", "higher"}:
        raise MetadataError("metric.direction must be lower or higher")
    reference = _mapping(meta["reference"], {"path", "source_definition"}, "reference")
    _text(reference["path"], "reference.path", nullable=True)
    _text(reference["source_definition"], "reference.source_definition", nullable=True)
    if reference["path"] is not None:
        path = Path(reference["path"])
        if path.is_absolute() or ".." in path.parts:
            raise MetadataError("reference.path must be a task-relative path")
    score = _mapping(
        meta["score"], {"value", "source_sha256", "signature_sha256", "eligible"}, "score",
    )
    value = score["value"]
    if value is not None and (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise MetadataError("score.value must be a finite number or null")
    if type(score["eligible"]) is not bool:
        raise MetadataError("score.eligible must be a boolean")
    _digest(score["source_sha256"], "score.source_sha256")
    _digest(score["signature_sha256"], "score.signature_sha256")
    evidence = _mapping(
        meta["evidence"], {"original", "signature_definition", "records", "runs"}, "evidence",
    )
    original = evidence["original"]
    if not isinstance(original, str) or (
        _GIT_LOCATOR.fullmatch(original) is None
        and _HF_OBJECT_LOCATOR.fullmatch(original) is None
    ):
        raise MetadataError(
            "evidence.original must be git:<full commit>:<original path> or "
            "hf://datasets/Jakumetsu/the-climb-bench-eval@<full revision>"
            "/archives/objects/<raw SHA-256>"
        )
    _text(evidence["signature_definition"], "evidence.signature_definition", nullable=True)
    if not isinstance(evidence["records"], list):
        raise MetadataError("evidence.records must be a list of immutable record locators")
    for record in evidence["records"]:
        _text(record, "evidence.records entry")
    runs = _mapping(evidence["runs"], {"count", "unit"}, "evidence.runs")
    count = runs["count"]
    if count is not None and (type(count) is not int or count < 0):
        raise MetadataError("evidence.runs.count must be a nonnegative integer or null")
    _text(runs["unit"], "evidence.runs.unit")
    if not isinstance(meta["attributes"], dict):
        raise MetadataError("attributes must be a mapping")
    _json_value(meta, "metadata")
    if mode is not None and mode not in {"precomputed", "rerun"}:
        raise MetadataError("mode must be precomputed or rerun")
    reward_rung = rung is not None and rung.lower() in {"l1", "l2", "l3", "baseline"}
    if reward_rung and score["eligible"]:
        if score["source_sha256"] is None or score["signature_sha256"] is None:
            raise MetadataError("an eligible rung requires its original source/signature digests")
        if mode == "precomputed" and value is None:
            raise MetadataError("an eligible precomputed rung requires its measured value")
        if reference["source_definition"] is None or evidence["signature_definition"] is None:
            raise MetadataError("an eligible measured rung requires its original digest definitions")


def load_metadata(path: Path) -> dict:
    """Read one current metadata record; historical YAML is never rewritten."""
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise MetadataError(f"{path}: cannot read current metadata: {exc}") from exc
    validate_metadata(metadata)
    return metadata


def write_metadata(path: Path, metadata: dict) -> None:
    """Write a validated current record in the uniform JSON subset of YAML."""
    validate_metadata(metadata)
    path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
