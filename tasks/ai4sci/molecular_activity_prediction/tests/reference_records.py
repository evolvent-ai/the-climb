"""Validate author-side held-out-seed records before they become ladder anchors."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import statistics

from common import EvaluationError, digest, manifest_digest
from pipeline.step_3_scorer import source_average

# Anchors are measured on seeds that took no part in method selection.
# The authoritative list is spec['qc_training_seeds']; this mirror exists so the
# author-side driver can iterate without a grader path, and validate_record
# rejects any record whose seeds disagree with the spec.
SEEDS = list(range(5, 60))
REFERENCES = ("baseline", "l1", "l2", "l3")
METRICS = ("r2", "rmse", "mae", "pearson", "spearman", "hit_rate_at_10pct", "enrichment_at_10pct")


def summaries(receipts: list[dict]) -> dict:
    result = {}
    for name in METRICS:
        values = [r["metrics"][name] for r in receipts if r["metrics"].get(name) is not None]
        result[name] = {"mean": statistics.mean(values) if values else None,
                        "sample_std": statistics.stdev(values) if len(values) > 1 else None,
                        "valid_seeds": len(values)}
    return result


def validate_record(record: dict, grader: Path, *, split: str) -> dict:
    if split != "final_test":
        raise EvaluationError("final_reference_only")
    expected_mode = "full_reference"
    receipts = record.get("receipts", [])
    data_hash = digest((grader / "data/manifest.json").read_bytes())
    metric_hash = digest((grader / "_handout/metrics.py").read_bytes())
    spec = json.loads((grader / "ladder/spec.json").read_text())
    scoring = spec["scoring"]
    aliases = json.loads((grader / "contracts/molecular.json").read_text())["phase_budget_aliases"]
    seeds = spec.get("qc_training_seeds")
    if (not isinstance(seeds, list) or seeds != SEEDS
            or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds)):
        raise EvaluationError("invalid_reference_seed_panel")
    joint_raw = (grader / "data/blind/manifest.json").read_bytes()
    joint_hash = digest(joint_raw)
    joint = json.loads(joint_raw)
    core = json.loads((grader / "data/manifest.json").read_text())
    if (core["blind_data"]["manifest_sha256"] != joint_hash
            or scoring["benchmark_id"] != "blind_train_final_v1"
            or scoring["aggregation"] != "equal_source_mean"
            or scoring["sources"] != joint["sources"]):
        raise EvaluationError("reference_scoring_protocol_mismatch")
    counts = joint["splits"][split]["sources"]
    count = joint["splits"][split]["count"]
    files = record.get("source_files", {})
    if (record.get("schema_version") != 3 or record.get("status") != "ok"
            or record.get("benchmark_id") != scoring["benchmark_id"]
            or record.get("scoring") != scoring or record.get("blind_manifest_sha256") != joint_hash
            or record.get("reference") not in REFERENCES or record.get("mode") != expected_mode
            or record.get("split") != split or record.get("seeds") != seeds
            or len(receipts) != len(seeds)
            or record.get("data_manifest_sha256") != data_hash or record.get("metric_sha256") != metric_hash
            or {aliases.get(k, k): v
                for k, v in record.get("phase_budgets", {}).items()} != spec["phase_budgets"]
            or not isinstance(files, dict) or not files
            or any(not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{64}", v) for v in files.values())
            or record.get("source_sha256") != manifest_digest(files)
            or record.get("source_sha256") not in {
                spec.get("frozen_references", {}).get(record.get("reference")),
                spec.get("installed_references", {}).get(record.get("reference"))}):
        raise EvaluationError("invalid_reference_record")
    for seed, receipt in zip(seeds, receipts):
        value = receipt.get("metrics", {}).get("r2")
        if (receipt.get("status") != "ok" or receipt.get("protocol") != "train_reproduce"
                or receipt.get("benchmark_id") != scoring["benchmark_id"]
                or receipt.get("scoring") != scoring
                or receipt.get("metric_sha256") != metric_hash
                or receipt.get("blind_manifest_sha256") != joint_hash
                or receipt.get("checkpoint_policy") != "fixed_configuration_final_checkpoint"
                or receipt.get("development_observations") != 0
                or receipt.get("training_counts") != joint["splits"]["train"]
                or receipt.get("mode") != "reference" or receipt.get("reference_seed") != seed
                or receipt.get("reference_split") != split
                or receipt.get("submission", {}).get("files") != files
                or receipt.get("submission", {}).get("source_sha256") != record["source_sha256"]
                or receipt.get("data_manifest_sha256") != data_hash
                or receipt.get("metrics", {}).get("n") != count
                or [p.get("phase") for p in receipt.get("phases", [])] != ["prepare", "train", "predict"]
                or isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value)):
            raise EvaluationError("invalid_reference_receipt")
        by_source = receipt.get("paper_metrics", {})
        try:
            if (set(by_source) != set(counts)
                    or any(by_source[name].get("n") != n for name, n in counts.items())
                    or receipt["metrics"] != source_average(by_source, grader)):
                raise ValueError("reference source average differs")
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
            raise EvaluationError("invalid_reference_receipt") from exc
        for phase in receipt["phases"]:
            seconds = phase.get("seconds_with_dependencies", phase.get("seconds"))
            if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                    or not math.isfinite(seconds) or not 0 <= seconds <= spec["phase_budgets"][phase["phase"] + "_sec"]):
                raise EvaluationError("reference_budget_exceeded")
    aggregate = summaries(receipts)
    if record.get("metrics") != aggregate or record.get("mean_r2") != aggregate["r2"]["mean"]:
        raise EvaluationError("invalid_reference_aggregate")
    return record


def make_record(reference: str, split: str, receipts: list[dict], grader: Path) -> dict:
    spec = json.loads((grader / "ladder/spec.json").read_text())
    record = {"schema_version": 3, "status": "ok", "reference": reference, "split": split,
              "benchmark_id": spec["scoring"]["benchmark_id"], "scoring": spec["scoring"],
              "mode": "full_reference", "seeds": spec["qc_training_seeds"],
              "receipts": receipts, "source_files": receipts[0]["submission"]["files"],
              "source_sha256": receipts[0]["submission"]["source_sha256"],
              "data_manifest_sha256": digest((grader / "data/manifest.json").read_bytes()),
              "blind_manifest_sha256": digest((grader / "data/blind/manifest.json").read_bytes()),
              "metric_sha256": digest((grader / "_handout/metrics.py").read_bytes()),
              "phase_budgets": json.loads((grader / "ladder/spec.json").read_text())["phase_budgets"],
              "runtime_acceptance": "pending",
              "metrics": summaries(receipts)}
    record["mean_r2"] = record["metrics"]["r2"]["mean"]
    return validate_record(record, grader, split=split)
