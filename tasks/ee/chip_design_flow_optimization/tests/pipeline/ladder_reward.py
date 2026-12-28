"""Continuous reward from measured, hash-bound references; never invent missing scores."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from metadata import load_metadata

from .metrics import REFERENCE_POINT

_DIGEST = re.compile(r"[0-9a-f]{64}\Z")


def canonical_digest(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def _number(value: object, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"missing or non-finite {name}")
    return float(value)


def _signed_value(metadata: dict, receipt_path: Path, evaluation_sha256: str) -> float:
    score = metadata["score"]
    value = _number(score["value"], "reference score")
    source_hash = score["source_sha256"]
    if not isinstance(source_hash, str) or not _DIGEST.fullmatch(source_hash):
        raise ValueError("reference source digest missing")
    receipt_bytes = receipt_path.read_bytes()
    receipt = json.loads(receipt_bytes)
    if (receipt.get("evaluation_sha256") != evaluation_sha256
            or receipt.get("source_sha256") != source_hash
            or _number(receipt.get("value"), "receipt score") != value):
        raise ValueError("reference receipt does not match evaluator, source and score")
    signature = canonical_digest({
        "value": value,
        "source_sha256": source_hash,
        "evaluation_sha256": evaluation_sha256,
        "receipt_sha256": hashlib.sha256(receipt_bytes).hexdigest(),
    })
    if score["signature_sha256"] != signature:
        raise ValueError("reference content-binding digest mismatch")
    return value


def _segment(value: float, lower: float, upper: float) -> float:
    return max(0.0, min(1.0, (value - lower) / (upper - lower)))


def _stretch_horizon(root: Path, metadata: dict, evaluation_sha256: str, anchors: list[float]) -> float:
    """Validate the linear class-6 stretch horizon and its box-volume sanity bound."""
    if metadata["score"]["eligible"] is not True:
        raise ValueError("horizon review is explicitly release-blocked")
    attributes = metadata["attributes"]
    if (attributes.get("type") != "proxy" or attributes.get("class") != 6
            or attributes.get("bound_kind") != "baseline_to_l3_gain_v1"
            or metadata["reference"]["path"] is not None or attributes.get("gamma") != 1.0
            or metadata["score"]["source_sha256"] is not None
            or metadata["score"]["signature_sha256"] is not None):
        raise ValueError("unsupported horizon contract")
    if (not isinstance(evaluation_sha256, str) or not _DIGEST.fullmatch(evaluation_sha256)
            or attributes.get("evaluation_sha256") != evaluation_sha256):
        raise ValueError("horizon evaluator mismatch")
    if attributes.get("reference_point") != list(REFERENCE_POINT):
        raise ValueError("horizon reference differs from the actual scorer")
    proof = (root / "l4/PROOF.md").read_bytes()
    if hashlib.sha256(proof).hexdigest() != attributes.get("proof_sha256"):
        raise ValueError("horizon proof digest mismatch")
    upper = _number(metadata["score"].get("value"), "stretch horizon")
    baseline, _, _, l3 = anchors
    expected = min(math.prod(REFERENCE_POINT), l3 + (l3 - baseline))
    if not math.isclose(upper, expected, rel_tol=1e-9, abs_tol=1e-6) or upper > math.prod(REFERENCE_POINT):
        raise ValueError("horizon value differs from its baseline-to-L3 stretch endpoint or exceeds box bound")
    return upper


def compute_reward(metric: float, valid: bool, tests_dir: Path, evaluation_sha256: str) -> dict[str, float]:
    """Load all calibrated levels and apply four monotone continuous segments.

    Hashes bind archived measurement contents; they are not a digital signature or a substitute
    for the recorded scientific review. No physical reference method is run during verification.
    """
    result = {
        "reward": 0.0, "ladder_progress": 0.0, "horizon_index": 0.0,
        "l1_clear": 0, "l2_clear": 0, "l3_clear": 0,
        "refs_available": 0, "refs_monotonic": 0, "reference_failed": 1,
    }
    root = tests_dir / "ladder"
    spec = json.loads((root / "spec.json").read_bytes())
    if spec.get("release_blocked") is not False or spec.get("release_ready") is not True:
        raise ValueError("reference calibration is explicitly release-blocked")
    binding = spec["identity_rebinding"]
    if binding.get("current_evaluation_sha256") != evaluation_sha256:
        raise ValueError("reference binding does not match the current evaluator")
    reference_evaluation = binding["reference_evaluation_sha256"]
    if not isinstance(reference_evaluation, str) or not _DIGEST.fullmatch(reference_evaluation):
        raise ValueError("reference binding lacks its historical evaluator identity")
    tolerance = _number(spec["tie_tolerance"], "absolute tie tolerance")
    if tolerance < 0:
        raise ValueError("tie tolerance must be nonnegative")
    baseline = _signed_value({"score": spec["baseline"]}, root / spec["baseline"]["receipt"], reference_evaluation)
    anchors = [baseline]
    for level in ("l1", "l2", "l3"):
        metadata = load_metadata(root / level / "meta.yaml")
        if metadata["score"]["eligible"] is not True:
            raise ValueError(f"{level} calibration is explicitly release-blocked")
        attributes = metadata["attributes"]
        receipt = root / level / attributes["measurement_receipt"]
        if attributes["measurement_evaluator_sha256"] != reference_evaluation:
            raise ValueError(f"{level} historical measurement evaluator mismatch")
        if hashlib.sha256(receipt.read_bytes()).hexdigest() != attributes["measurement_receipt_sha256"]:
            raise ValueError(f"{level} historical measurement receipt digest mismatch")
        anchors.append(_signed_value(metadata, receipt, reference_evaluation))
    horizon = spec["horizon"]
    upper = _number(horizon["value"], "stretch horizon")
    gamma = _number(horizon["gamma"], "horizon exponent")
    horizon_meta = load_metadata(root / "l4" / "meta.yaml")
    horizon_attributes = horizon_meta["attributes"]
    if (horizon_meta["score"]["value"] != upper or horizon_attributes["gamma"] != gamma
            or any(horizon.get(key) != horizon_attributes.get(key)
                   for key in ("type", "class", "bound_kind"))
            or horizon.get("source") != "none" or horizon_meta["reference"]["path"] is not None
            or horizon.get("proof") != "l4/PROOF.md"
            or spec.get("reference_point") != list(REFERENCE_POINT)):
        raise ValueError("horizon metadata mismatch")
    _stretch_horizon(root, horizon_meta, reference_evaluation, anchors)
    if any(right - left <= tolerance for left, right in zip(anchors, anchors[1:] + [upper])):
        raise ValueError("calibrated levels are not separated by more than tie_tolerance")
    result.update({"refs_available": 1, "refs_monotonic": 1, "reference_failed": 0})
    result.update(zip(("baseline_metric", "l1_metric", "l2_metric", "l3_metric"), anchors))
    result["horizon_value"] = upper
    if not valid:
        return result
    _number(metric, "candidate metric")
    progress = sum(_segment(metric, left, right) for left, right in zip(anchors, anchors[1:]))
    horizon_index = _segment(metric, anchors[-1], upper) ** gamma
    result.update({"ladder_progress": progress, "horizon_index": horizon_index,
                   "reward": progress + horizon_index})
    for index, target in enumerate(anchors[1:], 1):
        result[f"l{index}_clear"] = int(metric > target + tolerance)
    return result
