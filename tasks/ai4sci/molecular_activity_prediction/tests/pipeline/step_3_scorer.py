"""Authoritative scorer: no candidate imports, dependencies, or deserialization."""
from __future__ import annotations

import csv
import importlib.util
import io
import json
from pathlib import Path

from common import EvaluationError, GRADER_DIR, stable_bytes
from pipeline import blind_data
from pipeline.step_1_submission import checked_data, data_manifest


def _metrics(grader_dir: Path):
    spec = importlib.util.spec_from_file_location("ionizable_trusted_metrics", grader_dir / "_handout/metrics.py")
    if spec is None or spec.loader is None:
        raise EvaluationError("scorer_unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pool(name: str, grader_dir: Path = GRADER_DIR) -> list[dict]:
    if name != "final_test":
        raise EvaluationError("hidden_final_test_only")
    raw, details = blind_data.checked_data(name, grader_dir), blind_data.manifest(grader_dir)
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    from collections import Counter
    if (len(rows) != details["splits"][name]["count"]
            or dict(Counter(row["source_id"] for row in rows)) != details["splits"][name]["sources"]):
        raise EvaluationError("pool_count_mismatch")
    return rows


def prediction_request(rows: list[dict]) -> dict:
    return {"smiles": [row["smiles"] for row in rows]}


def score(prediction_path: Path, rows: list[dict], grader_dir: Path = GRADER_DIR) -> dict:
    try:
        payload = json.loads(stable_bytes(prediction_path, max(4096, 64 * len(rows))))
        if not isinstance(payload, dict) or set(payload) != {"predictions"}:
            raise ValueError("invalid prediction envelope")
        if rows and "source_id" in rows[0]:
            native = blind_data.native_predictions(payload["predictions"], rows, grader_dir)
            return source_average(_grouped_metrics(native, rows, grader_dir), grader_dir)
        return _metrics(grader_dir).regression_metrics(
            [float(r["transfection_efficiency"]) for r in rows], payload["predictions"],
            [r["lipid_id"] for r in rows])
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        raise EvaluationError("malformed_output") from exc


def _grouped_metrics(predicted, rows: list[dict], grader_dir: Path) -> dict:
    if not isinstance(predicted, list) or len(predicted) != len(rows):
        raise ValueError("prediction count mismatch")
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row["source_id"], []).append(i)
    metrics = _metrics(grader_dir)
    return {source: metrics.regression_metrics(
        [float(rows[i]["transfection_efficiency"]) for i in ids], [predicted[i] for i in ids],
        [rows[i]["lipid_id"] for i in ids]) for source, ids in sorted(groups.items())}


def source_average(by_source: dict, grader_dir: Path = GRADER_DIR) -> dict:
    return _metrics(grader_dir).source_average_metrics(by_source)


def paper_metrics(prediction_path: Path, rows: list[dict], grader_dir: Path = GRADER_DIR) -> dict:
    if not rows or "source_id" not in rows[0]:
        return {}
    try:
        payload = json.loads(stable_bytes(prediction_path, max(4096, 64 * len(rows))))
        if not isinstance(payload, dict) or set(payload) != {"predictions"}:
            raise ValueError("invalid prediction envelope")
        native = blind_data.native_predictions(payload["predictions"], rows, grader_dir)
        return _grouped_metrics(native, rows, grader_dir)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        raise EvaluationError("malformed_output") from exc


def source_diagnostics(prediction_path: Path, rows: list[dict], split: str,
                       grader_dir: Path = GRADER_DIR) -> dict:
    """Private, author-side comparisons; never averaged into the primary metric."""
    manifest = data_manifest(grader_dir)
    if manifest.get("schema_version", 0) < 3:
        return {}
    payload = json.loads(stable_bytes(prediction_path, max(4096, 64 * len(rows))))
    if not isinstance(payload, dict) or set(payload) != {"predictions"}:
        raise EvaluationError("malformed_output")
    predicted = blind_data.native_predictions(payload["predictions"], rows, grader_dir)
    if len(predicted) != len(rows):
        raise EvaluationError("malformed_output")
    if rows and "source_id" in rows[0]:
        selected = [i for i, row in enumerate(rows) if row["source_id"] == "agile"]
        predicted = [predicted[i] for i in selected]
        rows = [{**rows[i], "lipid_id": rows[i]["lipid_id"].removeprefix("agile:")} for i in selected]
    members = {r["lipid_id"]: r for r in manifest["splits"][split]["members"]}
    if set(members) != {r["lipid_id"] for r in rows}:
        raise EvaluationError("diagnostic_membership_mismatch")
    groups = {}
    for source in sorted(manifest["sources"]):
        groups[source] = {key for key, r in members.items() if r["source_id"] == source}
    groups["original_official_subset"] = set(manifest["official_diagnostic"]["members"][split])
    metrics = _metrics(grader_dir)
    result = {}
    for name, selected in groups.items():
        indices = [i for i, r in enumerate(rows) if r["lipid_id"] in selected]
        actual = [float(rows[i]["transfection_efficiency"]) for i in indices]
        if len(actual) < 2 or max(actual) == min(actual):
            result[name] = {"n": len(actual), "r2": None, "status": "insufficient_target_variation"}
        else:
            result[name] = metrics.regression_metrics(actual, [predicted[i] for i in indices],
                                                     [rows[i]["lipid_id"] for i in indices])
    return result


def coarse(result: dict) -> dict:
    return {"scores": {key: round(result[key], 4) for key in ("r2", "spearman")
                       if result[key] is not None}}
