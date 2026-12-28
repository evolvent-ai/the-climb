"""Validate the selected installed protocol and its immutable reference receipts."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat

from rerun_ladder import (
    FIXED_SCORE_AUTHORITY, RUNGS, _evidence_file, baseline_binding,
    fixed_baseline_mode, load_metadata, protocol_binding, release_receipt_path,
    runtime_input_binding, score_authority, sha256, validate_metadata,
)


def reference_binding(tests: Path, spec: dict) -> dict:
    current = protocol_binding(tests, spec)
    declaration = spec["historical_installation_binding"]
    if declaration.get("file") != "ladder/current_installation_binding.json":
        raise ValueError("unsupported historical installation binding")
    path = tests / declaration["file"]
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > 65536:
        raise ValueError("installation binding must be a bounded regular file")
    if sha256(path) != declaration.get("sha256"):
        raise ValueError("installation binding digest mismatch")
    binding = json.loads(path.read_text())
    if (binding.get("schema_version") != 1 or binding.get("current_protocol")
            != {key: value for key, value in current.items() if key != "sha256"}):
        raise ValueError("current implementation differs from its installation binding")
    if binding.get("current_spec") != {
        key: value for key, value in spec.items() if key != "historical_installation_binding"
    }:
        raise ValueError("current ladder contract differs from its installation binding")
    historical = binding["historical_protocol"]
    if historical["contract"] != current["contract"]:
        raise ValueError("historical scientific contract differs")
    selected = tests / "private/hidden_generator_v5.py"
    sidecar = selected.with_suffix(".sha256")
    if (Path(os.environ["TASK_PRIVATE_GENERATOR_PATH"]).resolve() != selected.resolve()
            or Path(os.environ["TASK_PRIVATE_GENERATOR_SHA256_FILE"]).resolve() != sidecar.resolve()
            or sidecar.read_text().strip() != current["files"]["production_generator.py"]
            or current["files"]["private/hidden_generator_v5.py"]
                != current["files"]["production_generator.py"]):
        raise ValueError("selected private generator differs")
    encoded = json.dumps(historical, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {"historical_protocol_sha256": hashlib.sha256(encoded).hexdigest(),
            "current_protocol_sha256": current["sha256"]}


def load_release(tests: Path, spec: dict, sources: dict[str, str]) -> dict:
    if spec.get("ladder_mode") != "rerun" or spec.get("release_blocked", True):
        raise ValueError("the live ladder has not been formally signed")
    identity = reference_binding(tests, spec)
    config = spec["rerun"]
    receipt_file = release_receipt_path(spec)
    path = _evidence_file(tests, receipt_file)
    digest = sha256(path)
    if digest != config.get("signature_sha256"):
        raise ValueError("rerun release receipt signature mismatch")
    receipt = json.loads(path.read_text())
    fixed = fixed_baseline_mode(spec)
    if (
        receipt.get("schema_version") != (4 if fixed else 3)
        or receipt.get("ladder_mode") != "rerun"
        or receipt.get("score_authority") != score_authority(spec)
        or (fixed and config.get("score_authority") != FIXED_SCORE_AUTHORITY)
        or receipt.get("metric") != spec["metric"]
        or receipt.get("sources") != sources
        or receipt.get("protocol_sha256") != identity["historical_protocol_sha256"]
        or receipt.get("runtime_inputs") != runtime_input_binding(tests)
        or not re.fullmatch(
            r"ghcr\.io/[^@]+@sha256:[0-9a-f]{64}",
            str(receipt.get("calibration_image", "")),
        )
    ):
        raise ValueError("rerun receipt source/protocol binding mismatch")
    evidence = receipt.get("evidence")
    if not isinstance(evidence, dict) or "formal" not in evidence:
        raise ValueError("formal calibration evidence is missing")
    for item in evidence.values():
        if sha256(_evidence_file(tests, item["file"])) != item["sha256"]:
            raise ValueError("formal calibration evidence signature mismatch")
    scores = receipt["audit_scores"]
    if set(scores) != {"baseline", *RUNGS} or not all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        for value in scores.values()
    ):
        raise ValueError("invalid audit scores")
    if fixed:
        baseline_evidence = evidence.get("baseline")
        if not isinstance(baseline_evidence, dict):
            raise ValueError("measured baseline evidence is missing")
        baseline_report = json.loads(
            _evidence_file(tests, baseline_evidence["file"]).read_text()
        )
        baseline = baseline_binding(baseline_report, baseline_evidence["sha256"])
        if (
            receipt.get("fixed_baseline") != baseline
            or baseline["value"] != scores["baseline"]
            or baseline["source_sha256"] != sources["baseline"]
            or baseline["calibration_image"] != receipt["calibration_image"]
            or baseline["protocol_sha256"] != receipt["protocol_sha256"]
            or baseline["runtime_inputs"] != receipt["runtime_inputs"]
            or spec.get("baseline") != {
                "value": baseline["value"], "source": "release_calibration",
                "authority": "signed_release",
                "source_sha256": baseline["source_sha256"],
                "measurement_sha256": baseline["measurement_sha256"],
                "signature_file": receipt_file, "signature_sha256": digest,
            }
        ):
            raise ValueError("fixed baseline source/measurement binding mismatch")
    for rung in RUNGS:
        meta = load_metadata(tests / "ladder" / rung.lower() / "meta.yaml")
        validate_metadata(meta, rung=rung, mode="rerun")
        score = meta["score"]
        attributes = meta["attributes"]
        if (
            not score["eligible"]
            or attributes.get("signature_file") != receipt_file
            or score.get("signature_sha256") != digest
            or score.get("source_sha256") != sources[rung]
            or attributes.get("authority") != "audit_only"
            or score.get("value") != scores[rung]
        ):
            raise ValueError(f"{rung} signed metadata mismatch")
    return receipt
