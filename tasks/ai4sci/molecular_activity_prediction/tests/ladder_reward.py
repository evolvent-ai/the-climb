"""Frozen, signed higher-is-better ladder with an R2=1 horizon.

Release and runtime acceptance are publication metadata, not scoring gates.
Numerical anchors still require intact signatures and valid held-out-seed records.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"))
from metadata import load_metadata


from common import EvaluationError, GRADER_DIR, digest, stable_bytes
from reference_records import validate_record


def _signed_score(grader_dir: Path, name: str) -> float:
    meta = load_metadata(grader_dir / "ladder" / name / "meta.yaml")
    score = meta.get("score", {})
    value = score.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise EvaluationError("references_unsigned")
    rel = Path(meta["attributes"].get("measurement_path", ""))
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise EvaluationError("invalid_reference_signature")
    raw = stable_bytes(grader_dir / "ladder" / rel, 4 * 1024**2)
    record = json.loads(raw)
    validate_record(record, grader_dir, split="final_test")
    expected = name
    if (digest(raw) != score.get("signature_sha256")
            or record.get("reference") != expected
            or record.get("source_sha256") != score.get("source_sha256")
            or record.get("mean_r2") != value
            or record.get("mode") != "full_reference"
            or record.get("seeds") != json.loads(
                (grader_dir / "ladder/spec.json").read_text())["qc_training_seeds"]
            or record.get("data_manifest_sha256") != digest((grader_dir / "data/manifest.json").read_bytes())
            or record.get("metric_sha256") != digest((grader_dir / "_handout/metrics.py").read_bytes())):
        raise EvaluationError("invalid_reference_signature")
    return float(value)


def reward_for(metric: float, grader_dir: Path = GRADER_DIR) -> dict:
    spec = json.loads((grader_dir / "ladder/spec.json").read_text())
    if not math.isfinite(metric):
        raise EvaluationError("invalid_metric")
    values = [_signed_score(grader_dir, name) for name in ("baseline", "l1", "l2", "l3")]
    tau = float(spec["tie_tolerance"])
    if tau < 0 or not math.isfinite(tau) or any(b - a <= tau for a, b in zip(values, values[1:])):
        raise EvaluationError("invalid_reference_order")
    horizon, gamma = float(spec["horizon"]["value"]), float(spec["horizon"]["gamma"])
    if horizon != 1.0 or gamma <= 0 or values[-1] >= horizon:
        raise EvaluationError("invalid_horizon")
    segment = lambda a, b: max(0.0, min(1.0, (metric - a) / (b - a)))
    progress = sum(segment(a, b) for a, b in zip(values, values[1:]))
    clear = [metric >= value - tau for value in values[1:]]
    distance = max(0.0, min(1.0, (metric - values[-1]) / (horizon - values[-1])))
    index = distance**gamma if clear[-1] else 0.0
    return {"reward": progress + index, "ladder_progress": progress, "horizon_index": index,
            "l1_clear": clear[0], "l2_clear": clear[1], "l3_clear": clear[2], "status": "ok"}
