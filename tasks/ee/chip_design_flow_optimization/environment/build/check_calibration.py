#!/usr/bin/env python3
"""Read-only full-rebuild calibration gate; drift requires a new operator-approved QC."""

import argparse
import importlib
import json
from pathlib import Path
import sys


PUBLIC_CONFIG_KEYS = (
    "schema_version",
    "measurement_ready",
    "baseline",
    "baseline_receipt",
    "baseline_receipt_sha256",
    "evaluator",
    "limits",
    "resources",
)
PUBLIC_CONFIG_NOTE = (
    "Public 15.0 ns feedback profile used by dev_evaluate.py and loop-test. "
    "Both profiles share the same limits and 7200-second outer cap."
)


def _read_regular(path: Path, name: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"calibration input must be a regular file: {name}")
    return path.read_bytes()


def _matching_bytes(private: Path, public: Path, name: str) -> bytes:
    contents = _read_regular(private / name, name)
    if _read_regular(public / name, name) != contents:
        raise RuntimeError(f"public/private calibration bytes differ: {name}")
    return contents


def public_evaluation_config(private_settings: dict) -> dict:
    """Return feedback-only settings and a feedback-only note for dev_evaluate.py."""
    if not isinstance(private_settings, dict):
        raise RuntimeError("evaluation_config.json must be a JSON object")
    public = {key: private_settings[key] for key in PUBLIC_CONFIG_KEYS if key in private_settings}
    public["note"] = PUBLIC_CONFIG_NOTE
    return public


def verify_calibration(private: Path, public: Path, measured_baseline) -> dict:
    private_settings = json.loads(_read_regular(private / "evaluation_config.json", "evaluation_config.json"))
    public_settings = json.loads(_read_regular(public / "evaluation_config.json", "evaluation_config.json"))
    if not isinstance(private_settings, dict) or not isinstance(public_settings, dict):
        raise RuntimeError("calibration settings must be JSON objects")
    if public_settings != public_evaluation_config(private_settings):
        raise RuntimeError("public evaluation_config.json must contain only feedback settings")
    if private_settings.get("measurement_ready") is not True:
        raise RuntimeError("full rebuild requires an approved measured feedback normalizer")
    _matching_bytes(private, public, private_settings["baseline_receipt"])
    feedback_baselines = [
        measured_baseline(private, private_settings, "feedback"),
        measured_baseline(public, public_settings, "feedback"),
    ]
    if feedback_baselines[0] != feedback_baselines[1]:
        raise RuntimeError("public/private measured baselines differ")
    final_profile = private_settings.get("final_profile")
    if not isinstance(final_profile, dict) or final_profile.get("measurement_ready") is not True:
        raise RuntimeError("full rebuild requires an approved measured final normalizer")
    final_baseline = measured_baseline(private, private_settings, "final")
    return {
        "status": "verified",
        "baseline": feedback_baselines[0],
        "final_baseline": final_baseline,
        "physical_evaluations": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-dir", type=Path, default=Path("/opt/task_grader"))
    parser.add_argument("--public-dir", type=Path, default=Path("/opt/flow/dev_evaluator"))
    parser.add_argument("--write-public-config", type=Path, default=None)
    args = parser.parse_args()
    if args.write_public_config is not None:
        private_settings = json.loads(_read_regular(args.private_dir / "evaluation_config.json", "evaluation_config.json"))
        args.write_public_config.write_text(
            json.dumps(public_evaluation_config(private_settings), indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        return
    sys.path.insert(0, str(args.private_dir))
    scorer = importlib.import_module("pipeline.step_3_scorer")
    print(json.dumps(verify_calibration(args.private_dir, args.public_dir, scorer.measured_baseline),
                     sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
