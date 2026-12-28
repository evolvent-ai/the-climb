#!/usr/bin/env python3
"""Clean train-reproduce verifier for CrystalGen-SUN."""

from __future__ import annotations

import concurrent.futures
import contextlib
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import queue
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import traceback
import zlib
from decimal import Decimal, ROUND_HALF_EVEN
from typing import NamedTuple, NoReturn

sys.path.insert(0, os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"))
from metadata import load_metadata

import yaml

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from pipeline import step_1_submission as submission  # noqa: E402
from pipeline import step_2_runner as runner  # noqa: E402
from pipeline import step_3_scorer as scorer  # noqa: E402
from pipeline import supervisor  # noqa: E402

_COMMITTED = False
_OUTPUT_FILES = (
    "reward.json",
    "reward_detail.json",
    "infrastructure_error.json",
)
# By default five independent generators share four GPUs (2+1+1+1).
# A declared four-GPU generator keeps all four devices and runs seeds in turn.
# Finish every generator before the five scientific scoring workers start.
_CONTRACT_DEVICES = 4
_GENERATION_WORKERS = 5
_SCORING_WORKERS = 5
# Match task.toml's total verifier/inference ceiling. Phase limits are caps
# within this shared wall; reserve time to reap workers and write the verdict.
_VERIFIER_WALL_SEC = 36_000
_VERIFIER_FINALIZE_RESERVE_SEC = 300


class ScoringInfrastructureFailure(RuntimeError):
    """A malformed or unavailable scorer must not become a scientific zero."""


def _phase_timeout(cap: int, deadline: float) -> int:
    return max(0, min(int(cap), math.floor(deadline - time.monotonic())))


def _debug() -> bool:
    return os.environ.get("TASK_DEBUG_ALLOW_SUBSET") == "1"


def _debug_int(name: str, default: int) -> int:
    if not _debug():
        return int(default)
    try:
        value = int(os.environ.get(name, default))
    except (TypeError, ValueError, OverflowError):
        return int(default)
    return value if value > 0 else int(default)


def _finite(value) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _round(value, digits: int = 6):
    result = _finite(value)
    return round(result, digits) if result is not None else None


def _quantize_score(value: float) -> float:
    """Use the same four-decimal wire representation in both entrypoints."""
    return float(
        Decimal(str(float(value))).quantize(Decimal("0.0001"), rounding=ROUND_HALF_EVEN)
    )


def _atomic_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    temporary = f"{path}.tmp.{os.getpid()}"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _clear_previous_outputs(log_dir: str) -> None:
    """A retry must never inherit a result from an earlier verifier process."""

    os.makedirs(log_dir, mode=0o700, exist_ok=True)
    for name in _OUTPUT_FILES:
        try:
            os.unlink(os.path.join(log_dir, name))
        except FileNotFoundError:
            pass


def _write_reward(log_dir: str, detail: dict) -> None:
    reward = _finite(detail.get("reward")) or 0.0
    _atomic_json(os.path.join(log_dir, "reward.json"), {"reward": reward})
    _atomic_json(os.path.join(log_dir, "reward_detail.json"), detail)


def _zero_detail(error: str) -> dict:
    return {
        "reward": 0.0,
        "effective_novel_prototypes": 0.0,
        "sun_score": 0.0,
        "score_metric": "effective_novel_prototypes",
        "l1_clear": 0,
        "l2_clear": 0,
        "l3_clear": 0,
        "ladder_progress": 0.0,
        "horizon_index": 0.0,
        "correctness": 0,
        "rmsd_gate_applied": False,
        "anti_collapse_gate_applied": False,
        "ladder_reward_applied": True,
        "refs_available": 0,
        "over_budget": 0,
        "dynamics_prep_wall_sec": 0.0,
        "dynamics_train_wall_sec": 0.0,
        "dynamics_generation_elapsed_sec": 0.0,
        "generation_seed_wall_sum_sec": 0.0,
        "training_curtailed": False,
        "dynamics_infer_wall_sec": 0.0,
        "dynamics_steps": 0,
        "dynamics_tokens": 0,
        "agent_n_requested": 0,
        "agent_n_returned": 0,
        "agent_n_valid": 0,
        "error": str(error)[:2000],
    }


def _agent_fail(log_dir: str, message: str) -> NoReturn:
    global _COMMITTED
    print(f"[agent failure] {message}", file=sys.stderr)
    _write_reward(log_dir, _zero_detail(message))
    _COMMITTED = True
    raise SystemExit(0)


def _infra_fail(log_dir: str, message: str) -> NoReturn:
    print(f"[infrastructure failure] {message}", file=sys.stderr)
    for name in ("reward.json", "reward_detail.json"):
        try:
            os.unlink(os.path.join(log_dir, name))
        except FileNotFoundError:
            pass
    _atomic_json(
        os.path.join(log_dir, "infrastructure_error.json"),
        {"infrastructure_error": True, "error": str(message)[:2000]},
    )
    raise SystemExit(75)


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _valid_digest(value) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def _require_digest(path: str, expected, label: str) -> None:
    if _debug():
        return
    if not _valid_digest(expected):
        raise RuntimeError(f"{label} digest is not pinned")
    actual = _sha256(path)
    if actual != str(expected).lower():
        raise RuntimeError(f"{label} digest mismatch: {actual} != {expected}")


def _load_spec(tests_dir: str) -> dict:
    path = os.path.join(tests_dir, "ladder", "spec.json")
    with open(path, encoding="utf-8") as handle:
        spec = json.load(handle)
    if spec.get("ladder_mode") != "precomputed":
        raise ValueError("CrystalGen requires a precomputed reference ladder")
    if spec.get("metric") != "effective_novel_prototypes" or spec.get("direction") != "higher":
        raise ValueError("unexpected metric contract")
    if int(spec.get("retrain_budget_sec", 0)) != 7200:
        raise ValueError("clean training wall must be 7200 seconds")
    # The preparation wall is now enforced on its own subprocess rather than
    # added onto the training budget, so it must be a real positive wall.
    if not 0 < int(spec.get("retrain_prep_budget_sec", 0)) <= 1800:
        raise ValueError("data-preparation wall must be within 1800 seconds")
    # Startup and the terminal save happen inside the training subprocess, so
    # its wall must exceed the fit budget; the excess is bounded so it cannot
    # quietly become extra training time.
    if not 0 < int(spec.get("retrain_finalize_budget_sec", 0)) <= 1200:
        raise ValueError("finalization allowance must be within 1200 seconds")
    hardware = spec.get("hardware")
    if not isinstance(hardware, dict) or int(hardware.get("gpus", 0)) != 4:
        raise ValueError("resource contract requires four GPUs")
    if hardware.get("gpu_types") != ["H200"]:
        raise ValueError("resource contract requires H200")
    headline = spec.get("headline")
    if (
        not isinstance(headline, dict)
        or int(headline.get("samples_per_seed", 0)) != 1024
        or int(headline.get("generation_seeds_per_verify", 0)) != 5
    ):
        raise ValueError("headline contract drift")
    # The signed spec also contains historical gate and loop_test settings. The
    # shared active score contract supersedes those without rewriting receipts:
    # SUN is never RMSD-gated, and the final reward maps it onto the ladder.
    with open(os.path.join(tests_dir, "score_config.json"), encoding="utf-8") as handle:
        score = json.load(handle)
    if (
        not isinstance(score, dict)
        or score.get("schema") != "task.crystalgen_sun.score.v3"
        or score.get("metric") != "effective_novel_prototypes"
        or score.get("direction") != "higher"
        or score.get("range") != [0.0, 5120.0]
        or score.get("decimal_places") != 4
        or score.get("rounding") != "ROUND_HALF_EVEN"
        or score.get("applies_rmsd_gate") is not False
        or score.get("applies_anti_collapse_gate") is not False
        or score.get("applies_ladder_reward") is not True
    ):
        raise ValueError("shared effective_novel_prototypes score contract mismatch")
    spec["score"] = score
    return spec


def _load_yaml(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected YAML mapping: {path}")
    return value


def _load_rung_scores(tests_dir: str, spec: dict) -> dict:
    protocol = str(spec["protocol_revision"])
    binding_path = os.path.join(tests_dir, "ladder", "source_binding.json")
    with open(binding_path, encoding="utf-8") as handle:
        binding = json.load(handle)
    if (binding.get("schema_version") != 1
            or binding.get("measured_spec") != "measured-spec.json"
            or binding.get("installed_spec") != "spec.json"):
        raise ValueError("invalid scientific-spec installation binding")
    _require_digest(os.path.join(tests_dir, "ladder", "spec.json"),
                    binding.get("installed_sha256"), "installed scientific spec")
    _require_digest(os.path.join(tests_dir, "ladder", "measured-spec.json"),
                    binding.get("measured_sha256"), "measured scientific spec")
    spec_digest = binding["measured_sha256"]
    refs = {
        "baseline": None,
        "L1": None,
        "L2": None,
        "L3": None,
        "from_reference": False,
        "source": "unavailable",
    }
    for label, directory in (
        ("baseline", "baseline"),
        ("L1", "l1"),
        ("L2", "l2"),
        ("L3", "l3"),
    ):
        meta = load_metadata(Path(tests_dir) / "ladder" / directory / "meta.yaml")
        score = meta.get("score")
        if not isinstance(score, dict):
            raise ValueError(f"{label} score record missing")
        value = _finite(score.get("value"))
        attributes = meta["attributes"]
        values = attributes.get("per_seed_values")
        retrain_values = attributes.get("per_retrain_values")
        count = attributes.get("generation_seed_count")
        expected_seeds = int(spec.get("headline", {}).get("generation_seeds_per_verify", 5))
        score_max = float(spec.get("score", {}).get("range", [0.0, 5120.0])[1])
        if (
            value is None
            or not 0.0 <= value <= score_max
            or count is None
            or int(count) != expected_seeds
            or meta["metric"]["name"] != "effective_novel_prototypes"
            or attributes.get("protocol_revision") != protocol
            or attributes.get("metric_spec_sha256") != spec_digest
            or not _valid_digest(score.get("signature_sha256"))
            or not _valid_digest(score.get("source_sha256"))
        ):
            raise ValueError(f"{label} reference record is incomplete")
        if retrain_values is not None:
            if not isinstance(retrain_values, list) or not retrain_values:
                raise ValueError(f"{label} reference record is incomplete")
            parsed_retrain = [_finite(item) for item in retrain_values]
            if (
                any(item is None or not 0.0 <= item <= score_max for item in parsed_retrain)
                or not math.isclose(
                    value,
                    sum(float(item) for item in parsed_retrain) / len(parsed_retrain),
                    rel_tol=1e-6,
                    abs_tol=1e-4,
                )
            ):
                raise ValueError(f"{label} reference values are inconsistent")
        elif values is not None:
            if not isinstance(values, list) or len(values) != expected_seeds:
                raise ValueError(f"{label} reference record is incomplete")
            parsed = [_finite(item) for item in values]
            if any(item is None or not 0.0 <= item <= score_max for item in parsed):
                raise ValueError(f"{label} reference values are inconsistent")
        refs[label] = value
    refs["from_reference"] = True
    refs["source"] = "frozen_meta"
    return refs


def _refs_monotonic(refs: dict, spec: dict) -> bool:
    values = [
        _finite(refs.get("baseline")),
        _finite(refs.get("L1")),
        _finite(refs.get("L2")),
        _finite(refs.get("L3")),
    ]
    if any(value is None for value in values):
        return False
    baseline, l1, l2, l3 = (float(value) for value in values)
    tolerance = float(spec.get("tie_tolerance", 1.0))
    score_max = float(spec.get("score", {}).get("range", [0.0, 5120.0])[1])
    if not (0.0 <= baseline < l1 < l2 < l3 < score_max):
        return False
    if any(
        upper - lower <= tolerance
        for lower, upper in ((baseline, l1), (l1, l2), (l2, l3))
    ):
        return False
    return True


def _segment(value: float, lower: float, upper: float) -> float:
    if not all(math.isfinite(item) for item in (value, lower, upper)):
        return 0.0
    if upper <= lower:
        return 0.0
    return max(0.0, min(1.0, (value - lower) / (upper - lower)))


def _ladder_reward_components(
    agent_metric: float,
    refs: dict,
    spec: dict,
    tolerance: float,
    correctness: bool,
) -> dict:
    """Map the unrounded SUN onto the signed ladder: progress + horizon."""
    zero = {
        "l1_clear": 0,
        "l2_clear": 0,
        "l3_clear": 0,
        "ladder_progress": 0.0,
        "horizon_index": 0.0,
        "reward": 0.0,
    }
    if not correctness or not _refs_monotonic(refs, spec):
        return zero
    baseline = float(refs["baseline"])
    l1 = float(refs["L1"])
    l2 = float(refs["L2"])
    l3 = float(refs["L3"])
    l1_clear = int(agent_metric >= l1 - tolerance)
    l2_clear = int(l1_clear and agent_metric >= l2 - tolerance)
    l3_clear = int(l2_clear and agent_metric >= l3 - tolerance)
    progress = (
        _segment(agent_metric, baseline, l1)
        + _segment(agent_metric, l1, l2)
        + _segment(agent_metric, l2, l3)
    )
    horizon = spec["horizon"]
    bound = float(horizon["value"])
    gamma = float(horizon["gamma"])
    horizon_index = (
        _segment(agent_metric, l3, bound) ** gamma if l3_clear else 0.0
    )
    return {
        "l1_clear": l1_clear,
        "l2_clear": l2_clear,
        "l3_clear": l3_clear,
        "ladder_progress": progress,
        "horizon_index": horizon_index,
        "reward": max(0.0, min(4.0, progress + horizon_index)),
    }


def _tree_sha256(root: str) -> str:
    root = os.path.realpath(root)
    if not os.path.isdir(root):
        raise FileNotFoundError(root)
    digest = hashlib.sha256()
    ignored = {".git", "__pycache__", ".pytest_cache", ".mypy_cache"}
    files: list[tuple[str, str]] = []
    for current, directories, names in os.walk(
        root, topdown=True, followlinks=False
    ):
        directories[:] = sorted(name for name in directories if name not in ignored)
        for name in sorted(names):
            path = os.path.join(current, name)
            relative = os.path.relpath(path, root).replace(os.sep, "/")
            if any(part in ignored for part in relative.split("/")):
                continue
            if relative.endswith((".pyc", ".pyo")):
                continue
            files.append((relative, path))
    for relative, path in sorted(files):
        info = os.stat(path, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode):
            raise RuntimeError(f"unsupported evaluator file: {relative}")
        digest.update(b"F\0" + relative.encode() + b"\0")
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def _git_head(root: str) -> str:
    completed = subprocess.run(
        ["/usr/bin/git", "-C", root, "rev-parse", "HEAD"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=10,
        text=True,
        env={
            "PATH": "/usr/bin:/bin",
            "HOME": "/nonexistent",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
        },
    )
    head = completed.stdout.strip().lower()
    if (
        completed.returncode != 0
        or len(head) != 40
        or any(character not in "0123456789abcdef" for character in head)
    ):
        raise RuntimeError("cannot attest evaluator git HEAD")
    return head


def _verify_runtime_versions(spec: dict) -> None:
    if _debug():
        return
    expected = spec.get("evaluator_runtime", {}).get("packages", {})
    if not isinstance(expected, dict) or not expected:
        raise RuntimeError("evaluator runtime versions are not pinned")
    for distribution, wanted in sorted(expected.items()):
        try:
            actual = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError(
                f"runtime distribution missing: {distribution}"
            ) from exc
        if actual != wanted:
            raise RuntimeError(
                f"runtime version mismatch for {distribution}: "
                f"{actual} != {wanted}"
            )


def _verify_coverage_pool(spec: dict, coverage_cache_path: str) -> None:
    """Attest the root-private MP-20 coverage/prototype pool against spec.json."""
    if not coverage_cache_path or not os.path.isfile(coverage_cache_path):
        raise FileNotFoundError(f"coverage cache missing: {coverage_cache_path}")
    if _debug():
        return
    cov_cfg = spec.get("coverage_pool", {})
    if not isinstance(cov_cfg, dict):
        raise RuntimeError("coverage_pool contract missing from spec.json")
    pinned_cache_sha = cov_cfg.get("cache_sha256")
    if _valid_digest(pinned_cache_sha):
        _require_digest(coverage_cache_path, pinned_cache_sha, "coverage cache")
    pool_dir = os.path.dirname(os.path.abspath(coverage_cache_path))
    manifest_path = os.path.join(pool_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"coverage pool manifest missing: {manifest_path}")
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema") != "task.crystalgen_sun.coverage_pool_manifest.v1"
        or manifest.get("cache_schema") != "task.crystalgen_sun.coverage_cache.v1"
    ):
        raise RuntimeError("coverage pool manifest schema mismatch")
    _require_digest(
        coverage_cache_path, manifest.get("cache_sha256"), "coverage pool cache"
    )
    contract = spec.get("data_contract", {})
    expected_test_sha = str(cov_cfg.get("test_csv_sha256", "")).lower()
    if expected_test_sha and manifest.get("test_csv_sha256") != expected_test_sha:
        raise RuntimeError("coverage pool test CSV digest mismatch")
    if (
        contract.get("train_csv_sha256")
        and manifest.get("train_csv_sha256") != contract.get("train_csv_sha256")
    ):
        raise RuntimeError("coverage pool train CSV digest mismatch")
    if (
        contract.get("val_csv_sha256")
        and manifest.get("val_csv_sha256") != contract.get("val_csv_sha256")
    ):
        raise RuntimeError("coverage pool val CSV digest mismatch")
    expected_counts = contract.get("split_counts")
    if isinstance(expected_counts, dict):
        expected_norm = {k: int(expected_counts[k]) for k in ("train", "val", "test")}
        if manifest.get("split_counts") != expected_norm:
            raise RuntimeError("coverage pool split counts mismatch")
    for spec_key, manifest_key in (
        ("expected_train_hprim_rep_count", "train_hprim_rep_count"),
        ("expected_train_af_anon_01_count", "train_af_anon_01_count"),
    ):
        if spec_key in cov_cfg and int(manifest.get(manifest_key, -1)) != int(cov_cfg[spec_key]):
            raise RuntimeError(f"coverage pool {manifest_key} mismatch")


def _verify_assets(
    spec: dict,
    tests_dir: str,
    ref_path: str,
    relaxer_path: str,
    *,
    coverage_cache_path: str = "",
    run_healthcheck: bool = True,
) -> None:
    _require_digest(
        relaxer_path,
        spec.get("relaxer", {}).get("weights_sha256"),
        "MatterSim weights",
    )
    _require_digest(
        ref_path,
        spec.get("reference_hull", {}).get("sha256"),
        "MP2020 reference",
    )
    if coverage_cache_path:
        _verify_coverage_pool(spec, coverage_cache_path)
    matcher = spec.get("structure_matcher", {})
    framework = scorer.framework_root()
    matcher_path = os.path.join(framework, str(matcher.get("source_file", "")))
    if not os.path.isfile(matcher_path):
        raise FileNotFoundError(f"matcher source missing: {matcher_path}")
    _require_digest(
        matcher_path, matcher.get("source_file_sha256"), "matcher source"
    )
    if not _debug():
        if _git_head(framework) != str(matcher.get("source_commit", "")).lower():
            raise RuntimeError("evaluator source commit mismatch")
        if _tree_sha256(framework) != matcher.get("source_tree_sha256"):
            raise RuntimeError("evaluator source tree mismatch")
    _verify_runtime_versions(spec)
    if not _debug() and run_healthcheck:
        scorer.run_evaluator_healthcheck(
            spec,
            tests_dir=tests_dir,
            ref_path=ref_path,
            relaxer_path=relaxer_path,
        )


def _require_canonical_split_counts(manifest: dict, contract: dict) -> None:
    expected = contract.get("split_counts")
    if not isinstance(expected, dict) or set(expected) != {"train", "val", "test"}:
        raise RuntimeError("canonical split counts are not pinned")
    expected = {name: int(expected[name]) for name in ("train", "val", "test")}
    if manifest.get("canonical_split_rows_expected") != expected:
        raise RuntimeError("manifest split-count declaration mismatch")
    splits = manifest.get("splits")
    if not isinstance(splits, dict):
        raise RuntimeError("manifest split records missing")
    for name, count in expected.items():
        source = splits.get(name, {}).get("source", {})
        if int(source.get("row_count", -1)) != count:
            raise RuntimeError(f"{name} source count mismatch")
        if name in {"train", "val"}:
            output = splits.get(name, {}).get("output", {})
            if int(output.get("row_count", -1)) != count:
                raise RuntimeError(f"{name} output count mismatch")


def _validate_and_stage_data(data_root: str, out_root: str, spec: dict) -> str:
    contract = spec["data_contract"]
    columns = list(contract["allowed_columns"])
    required = set(contract["required_nonempty_columns"])
    manifest_path = os.path.join(data_root, "manifest.json")
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"visible manifest missing: {manifest_path}")
    _require_digest(
        manifest_path,
        contract.get("visible_manifest_sha256"),
        "visible-data manifest",
    )
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not _debug() and manifest.get("canonical_verified") is not True:
        raise RuntimeError("visible registry is not canonically attested")
    if manifest.get("schema") != json.loads(Path(os.environ.get("TASK_CRYSTAL_CONTRACT", "/opt/task_contracts/crystal.json")).read_text())["visible_schema"]:
        raise RuntimeError("unexpected visible registry schema")
    if int(manifest.get("total_source_rows", -1)) != int(
        contract["total_structures"]
    ):
        raise RuntimeError("canonical MP-20 total count mismatch")
    if list(manifest.get("released_columns", [])) != columns:
        raise RuntimeError("visible column declaration mismatch")
    if set(manifest.get("released_splits", [])) != {"train", "val"}:
        raise RuntimeError("visible registry must release train and val only")
    if set(manifest.get("withheld_splits", [])) != {"test"}:
        raise RuntimeError("visible registry must withhold test")
    if not _debug():
        _require_canonical_split_counts(manifest, contract)

    os.makedirs(out_root, mode=0o755, exist_ok=True)
    seen: set[str] = set()
    for split in ("train", "val"):
        source = os.path.join(data_root, split, "structures.csv")
        node = manifest.get("splits", {}).get(split, {}).get("output", {})
        expected_digest = node.get("sha256")
        if not os.path.isfile(source) or _sha256(source) != expected_digest:
            raise RuntimeError(f"{split} CSV missing or digest-mismatched")
        expected_rows = int(node.get("row_count", -1))
        split_ids: set[str] = set()
        row_count = 0
        with open(source, encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if list(reader.fieldnames or []) != columns:
                raise RuntimeError(f"{split} CSV schema mismatch")
            for line_number, row in enumerate(reader, start=2):
                empty = [
                    column
                    for column in required
                    if not str(row.get(column) or "").strip()
                ]
                if empty:
                    raise RuntimeError(
                        f"{split}:{line_number} empty required fields {empty}"
                    )
                material_id = str(row["material_id"]).strip()
                if material_id in seen or material_id in split_ids:
                    raise RuntimeError(f"duplicate visible ID: {material_id}")
                split_ids.add(material_id)
                row_count += 1
        if row_count != expected_rows:
            raise RuntimeError(f"{split} row count mismatch")
        seen.update(split_ids)
        target = os.path.join(out_root, split)
        os.makedirs(target, mode=0o755, exist_ok=True)
        shutil.copyfile(source, os.path.join(target, "structures.csv"))
    shutil.copyfile(manifest_path, os.path.join(out_root, "manifest.json"))
    for current, directories, files in os.walk(out_root):
        os.chmod(current, 0o755)
        for name in directories:
            os.chmod(os.path.join(current, name), 0o755)
        for name in files:
            os.chmod(os.path.join(current, name), 0o644)
    return out_root


def _candidate_can_access_target(
    info: os.stat_result, candidate_uid: int, candidate_gid: int
) -> bool:
    """Conservatively model the credential-dropped child's target access."""

    if info.st_uid == candidate_uid:
        read_bit, write_bit, execute_bit = (
            stat.S_IRUSR,
            stat.S_IWUSR,
            stat.S_IXUSR,
        )
    elif info.st_gid == candidate_gid:
        read_bit, write_bit, execute_bit = (
            stat.S_IRGRP,
            stat.S_IWGRP,
            stat.S_IXGRP,
        )
    else:
        read_bit, write_bit, execute_bit = (
            stat.S_IROTH,
            stat.S_IWOTH,
            stat.S_IXOTH,
        )
    if stat.S_ISDIR(info.st_mode):
        return bool(info.st_mode & execute_bit)
    if stat.S_ISSOCK(info.st_mode):
        return bool(info.st_mode & write_bit)
    return bool(info.st_mode & read_bit)


@contextlib.contextmanager
def _root_private_paths(paths: list[str]):
    """Hide privileged paths from the fixed nobody-credential child.

    Writable paths are temporarily made root-only. A read-only input mount is
    accepted only when it is already inaccessible to the child; otherwise the
    verifier fails as infrastructure instead of silently exposing it.
    """

    if _debug() or os.geteuid() != 0:
        yield
        return
    import pwd

    account = pwd.getpwnam("nobody")
    candidate_uid = int(account.pw_uid)
    candidate_gid = int(account.pw_gid)
    changed: list[tuple[str, int, int, int]] = []
    try:
        for raw in paths:
            if not raw:
                continue
            path = os.path.realpath(raw)
            if not os.path.exists(path):
                continue
            before = os.stat(path, follow_symlinks=False)
            old_mode = stat.S_IMODE(before.st_mode)
            if not _candidate_can_access_target(
                before, candidate_uid, candidate_gid
            ):
                continue
            private_mode = 0o700 if stat.S_ISDIR(before.st_mode) else 0o600
            try:
                os.chmod(path, private_mode)
            except OSError:
                current = os.stat(path, follow_symlinks=False)
                if _candidate_can_access_target(
                    current, candidate_uid, candidate_gid
                ):
                    raise RuntimeError(
                        f"read-only secret path is visible to candidate: {path}"
                    )
                continue
            changed.append((path, old_mode, before.st_dev, before.st_ino))
            current = os.stat(path, follow_symlinks=False)
            if _candidate_can_access_target(
                current, candidate_uid, candidate_gid
            ):
                raise RuntimeError(
                    f"secret path is owned or accessible by candidate: {path}"
                )
        yield
    finally:
        for path, mode, device, inode in reversed(changed):
            try:
                current = os.stat(path, follow_symlinks=False)
                if (current.st_dev, current.st_ino) == (device, inode):
                    os.chmod(path, mode, follow_symlinks=False)
            except OSError:
                pass


def _failed_headline(n_requested: int, error: str) -> dict:
    return {
        "effective_novel_prototypes": 0.0,
        "sun_proto_cov": 0.0,
        "sun_proto_rate": 0.0,
        "cov_r": 0.0,
        "jsd_element": 1.0,
        "element_balance": 0.0,
        "unique_elements": 0,
        "n_passed": 0,
        "n_unique_novel_proto": 0,
        "nov_up_count": 0,
        "joint_sun": 0.0,
        "legacy_sun_mean": 0.0,
        "cross_seed_dup_rate": 0.0,
        "sun_mlff": 0.0,
        "stable_rate": 0.0,
        "unique_rate": 0.0,
        "novel_rate": 0.0,
        "rmsd_defined_rate": 0.0,
        "rmsd_mean": None,
        "rmsd_median": None,
        "rmsd_p90": None,
        "mean_energy_above_hull_per_atom": None,
        "n_requested": int(n_requested),
        "n_total": 0,
        "n_valid": 0,
        "correctness": 0,
        "infrastructure_error": 0,
        "error": error,
    }


def _panel_gpu_devices() -> list[str]:
    """Keep the enclosing runtime's four-device visibility and ordering."""
    rendered = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not rendered:
        return [str(index) for index in range(_CONTRACT_DEVICES)]
    devices = [part.strip() for part in rendered.split(",")]
    if (len(devices) != _CONTRACT_DEVICES
            or len(set(devices)) != _CONTRACT_DEVICES
            or any(not device or device == "-1" for device in devices)):
        raise RuntimeError("headline panel requires four distinct visible CUDA devices")
    return devices


def _generation_allocation(staged_app: str) -> tuple[int, int]:
    """Read GPU width and concurrency without importing candidate code.

    Four-device generators may share the same four visible devices while
    retaining their original shard count, shard sizes and random streams.
    They opt in explicitly because concurrent models also consume host RAM.
    """
    try:
        config = _load_yaml(os.path.join(staged_app, "config.yaml"))
    except FileNotFoundError:
        config = {}
    except (ValueError, yaml.YAMLError) as exc:
        raise ValueError("invalid generation configuration") from exc
    generation = config.get("generation", {})
    if not isinstance(generation, dict):
        raise ValueError("generation must be a mapping")
    count = generation.get("gpus_per_seed", 1)
    if type(count) is not int or count not in (1, _CONTRACT_DEVICES):
        raise ValueError("generation.gpus_per_seed must be 1 or 4")
    default_workers = 1 if count == _CONTRACT_DEVICES else _GENERATION_WORKERS
    workers = generation.get("max_concurrent_seeds", default_workers)
    if type(workers) is not int or not 1 <= workers <= _GENERATION_WORKERS:
        raise ValueError("generation.max_concurrent_seeds must be an integer from 1 to 5")
    return count, workers


def _generate_headline_seed(
    *,
    staged_app: str,
    model_dir: str,
    out_dir: str,
    n_requested: int,
    seed: int,
    gen_timeout: int,
    gpu: str | None = None,
) -> tuple[dict, float, int]:
    """Sample one headline seed. Returns (generated_or_failure, wall, timed_out).

    A failure is returned as {"failure": <headline dict>} so the caller can
    retain the failed slot and continue the remaining seeds.
    """
    if gen_timeout <= 0:
        return {"failure": _failed_headline(n_requested, "total verifier wall exhausted before generation")}, 0.0, 1
    generated = runner.run_generate(
        staged_app, out_dir, n_requested, seed, model_dir, gen_timeout, gpu=gpu
    )
    generation_wall = _finite(generated.get("wall_s")) or 0.0
    if not generated.get("ok"):
        return (
            {
                "failure": _failed_headline(
                    n_requested, f"generate: {generated.get('error', '')}"
                )
            },
            generation_wall,
            int(bool(generated.get("timed_out"))),
        )
    return generated, generation_wall, 0


def _generate_headline_panel(
    generation_seeds: list[int],
    *,
    staged_app: str,
    model_dir: str,
    out_dir: str,
    n_requested: int,
    gen_timeout: int,
    deadline: float,
) -> tuple[list[tuple[int, dict]], float, int]:
    """Generate isolated batches, retaining input order and failed slots."""
    if not generation_seeds:
        return [], 0.0, 0
    try:
        gpus_per_seed, concurrency = _generation_allocation(staged_app)
    except ValueError as exc:
        return [
            (seed, {"failure": _failed_headline(n_requested, str(exc))})
            for seed in generation_seeds
        ], 0.0, 0
    visible = _panel_gpu_devices()
    worker_count = min(concurrency, len(generation_seeds))
    if gpus_per_seed == _CONTRACT_DEVICES:
        slots = [",".join(visible)] * worker_count
    else:
        slots = [visible[index % _CONTRACT_DEVICES]
                 for index in range(worker_count)]
    devices: queue.Queue[str] = queue.Queue()
    for gpu in slots:
        devices.put(gpu)

    def generate(index: int, seed: int) -> tuple[dict, float, int]:
        gpu = devices.get()
        try:
            return _generate_headline_seed(
                staged_app=staged_app, model_dir=model_dir,
                out_dir=os.path.join(out_dir, f"seed_{index}"),
                n_requested=n_requested, seed=seed,
                gen_timeout=_phase_timeout(gen_timeout, deadline), gpu=gpu,
            )
        finally:
            devices.put(gpu)

    generated: list[dict] = [{} for _ in generation_seeds]
    walls = [0.0] * len(generation_seeds)
    timed_out = [0] * len(generation_seeds)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(slots)) as pool:
        pending = {
            pool.submit(generate, index, seed): index
            for index, seed in enumerate(generation_seeds)
        }
        for done in concurrent.futures.as_completed(pending):
            index = pending[done]
            generated[index], walls[index], timed_out[index] = done.result()
    return list(zip(generation_seeds, generated)), sum(walls), int(any(timed_out))


def _score_headline_seed(
    *,
    generated: dict,
    n_requested: int,
    seed: int,
    spec: dict,
    tests_dir: str,
    ref_path: str,
    relaxer_path: str,
    gpu: str,
    deadline: float,
) -> tuple[dict, float]:
    """Score one already-generated seed. Returns (result, scoring_wall).

    The caller assigns a GPU slot and has finished all generation.
    """
    if "failure" in generated:
        return generated["failure"], 0.0
    try:
        structures, returned = scorer.parse_structures_json(
            generated["structures_path"]
        )
    except Exception as exc:  # noqa: BLE001
        return (
            _failed_headline(
                n_requested, f"parse: {type(exc).__name__}: {exc}"
            ),
            0.0,
        )
    if returned > n_requested:
        return (
            _failed_headline(
                n_requested, f"returned {returned} outputs for N={n_requested}"
            ),
            0.0,
        )
    validate = scorer.load_validate_structure(tests_dir)
    valid = []
    for structure in structures:
        try:
            if validate(structure):
                valid.append(structure)
        except Exception:
            continue
    timeout = _phase_timeout(int(spec["per_artifact_score_timeout_sec"]), deadline)
    if timeout <= 0:
        return _failed_headline(n_requested, "total verifier wall exhausted before scientific scoring"), 0.0
    score_spec = dict(spec, per_artifact_score_timeout_sec=timeout)
    started = time.perf_counter()
    result = scorer.score_structures(
        valid,
        None,
        None,
        score_spec,
        shuffle_seed=seed,
        tests_dir=tests_dir,
        ref_path=ref_path,
        relaxer_path=relaxer_path,
        gpu=gpu,
        n_requested=n_requested,
    )
    scoring_wall = time.perf_counter() - started
    result["n_total"] = int(returned)
    result["n_valid"] = int(len(valid))
    return result, scoring_wall


def _score_generated_panel(
    generated_seeds: list[tuple[int, dict]],
    *,
    n_requested: int,
    spec: dict,
    tests_dir: str,
    ref_path: str,
    relaxer_path: str,
    deadline: float,
) -> tuple[list[dict], float]:
    """Score five batches across four GPUs; preserve seed order on completion."""
    if not generated_seeds:
        return [], 0.0
    visible = _panel_gpu_devices()
    devices: queue.Queue[str] = queue.Queue()
    for index in range(min(_SCORING_WORKERS, len(generated_seeds))):
        devices.put(visible[index % _CONTRACT_DEVICES])

    def score(seed: int, generated: dict) -> tuple[dict, float]:
        gpu = devices.get()
        try:
            timeout = _phase_timeout(int(spec["per_artifact_score_timeout_sec"]), deadline)
            if timeout <= 0:
                return _failed_headline(n_requested, "total verifier wall exhausted before scoring"), 0.0
            score_spec = dict(spec, per_artifact_score_timeout_sec=timeout)
            return _score_headline_seed(
                generated=generated, n_requested=n_requested, seed=seed,
                spec=score_spec, tests_dir=tests_dir, ref_path=ref_path,
                relaxer_path=relaxer_path, gpu=gpu, deadline=deadline,
            )
        finally:
            devices.put(gpu)

    results: list[dict] = [{} for _ in generated_seeds]
    walls = [0.0] * len(generated_seeds)
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(_SCORING_WORKERS, len(generated_seeds))
    ) as pool:
        pending = {
            pool.submit(score, seed, generated): index
            for index, (seed, generated) in enumerate(generated_seeds)
        }
        for done in concurrent.futures.as_completed(pending):
            index = pending[done]
            results[index], walls[index] = done.result()
    return results, sum(walls)


def _relax_and_aggregate_panel(
    generated_seeds: list[tuple[int, dict]],
    *,
    n_requested: int,
    spec: dict,
    tests_dir: str,
    ref_path: str,
    relaxer_path: str,
    coverage_cache_path: str,
    coverage_split: str,
    deadline: float,
) -> tuple[list[dict], dict, float]:
    """Relax five batches in parallel on GPU (no LMDB load), then aggregate jointly."""
    seed_count = len(generated_seeds)
    total_req = int(n_requested) * seed_count
    if not generated_seeds:
        return [], _failed_headline(0, "no headline seeds were generated"), 0.0

    visible = _panel_gpu_devices()
    devices: queue.Queue[str] = queue.Queue()
    for index in range(min(_SCORING_WORKERS, seed_count)):
        devices.put(visible[index % _CONTRACT_DEVICES])

    relax_dir = tempfile.mkdtemp(prefix="task_sun_mlff_relax_")
    try:
        validate = scorer.load_validate_structure(tests_dir)

        def relax_one(index: int, generated: dict) -> tuple[dict, float]:
            if "failure" in generated:
                return dict(generated["failure"]), 0.0
            try:
                structures, returned = scorer.parse_structures_json(
                    generated["structures_path"]
                )
            except Exception as exc:  # noqa: BLE001
                return _failed_headline(
                    n_requested, f"parse: {type(exc).__name__}: {exc}"
                ), 0.0
            if returned > n_requested:
                fail = _failed_headline(
                    n_requested, f"returned {returned} outputs for N={n_requested}"
                )
                fail["n_total"] = int(returned)
                return fail, 0.0
            valid = []
            for structure in structures:
                try:
                    if validate(structure):
                        valid.append(structure)
                except Exception:
                    continue
            gpu = devices.get()
            try:
                timeout = _phase_timeout(
                    int(spec["per_artifact_score_timeout_sec"]), deadline
                )
                if timeout <= 0:
                    fail = _failed_headline(
                        n_requested,
                        "total verifier wall exhausted before relaxation",
                    )
                    fail["n_total"] = int(returned)
                    fail["n_valid"] = int(len(valid))
                    return fail, 0.0
                out_pkl = os.path.join(relax_dir, f"seed_{index}.pkl")
                started = time.perf_counter()
                rel = scorer.relax_structures_batch(
                    valid,
                    n_requested,
                    spec,
                    out_pickle=out_pkl,
                    tests_dir=tests_dir,
                    relaxer_path=relaxer_path,
                    gpu=gpu,
                    timeout_sec=timeout,
                )
                wall = time.perf_counter() - started
                if not rel.get("ok"):
                    fail = _failed_headline(n_requested, str(rel.get("error", "relax failed")))
                    fail["infrastructure_error"] = int(bool(rel.get("infrastructure_error", 1)))
                    fail["n_total"] = int(returned)
                    fail["n_valid"] = int(len(valid))
                    return fail, wall
                return {
                    "correctness": 1,
                    "infrastructure_error": 0,
                    "n_requested": int(n_requested),
                    "n_total": int(returned),
                    "n_valid": int(len(valid)),
                    "out_pickle": out_pkl,
                    "error": "",
                }, wall
            finally:
                devices.put(gpu)

        seed_records: list[dict] = [{} for _ in generated_seeds]
        walls = [0.0] * seed_count
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(_SCORING_WORKERS, seed_count)
        ) as pool:
            pending = {
                pool.submit(relax_one, idx, gen): idx
                for idx, (_seed, gen) in enumerate(generated_seeds)
            }
            for done in concurrent.futures.as_completed(pending):
                idx = pending[done]
                seed_records[idx], walls[idx] = done.result()

        n_returned_total = sum(int(r.get("n_total", 0)) for r in seed_records)
        n_valid_total = sum(int(r.get("n_valid", 0)) for r in seed_records)
        any_infra = any(int(r.get("infrastructure_error", 0)) == 1 for r in seed_records)
        if any_infra or not all(int(r.get("correctness", 0)) == 1 for r in seed_records):
            first_err = next((str(r.get("error", "")) for r in seed_records if r.get("error")), "")
            failed_joint = _failed_headline(total_req, first_err or "seed relaxation failed")
            failed_joint["infrastructure_error"] = int(any_infra)
            failed_joint["n_total"] = n_returned_total
            failed_joint["n_valid"] = n_valid_total
            failed_joint["per_seed_legacy_sun"] = [0.0] * seed_count
            failed_joint["coverage_split"] = coverage_split
            return seed_records, failed_joint, sum(walls)

        agg_timeout = _phase_timeout(int(spec["per_artifact_score_timeout_sec"]), deadline)
        if agg_timeout <= 0:
            failed_joint = _failed_headline(
                total_req, "total verifier wall exhausted before joint aggregation"
            )
            failed_joint["n_total"] = n_returned_total
            failed_joint["n_valid"] = n_valid_total
            failed_joint["per_seed_legacy_sun"] = [0.0] * seed_count
            failed_joint["coverage_split"] = coverage_split
            return seed_records, failed_joint, sum(walls)

        agg_started = time.perf_counter()
        joint = scorer.aggregate_panel_results(
            [str(r["out_pickle"]) for r in seed_records],
            total_req,
            n_returned_total,
            n_valid_total,
            spec,
            tests_dir=tests_dir,
            ref_path=ref_path,
            coverage_cache_path=coverage_cache_path,
            coverage_split=coverage_split,
            timeout_sec=agg_timeout,
        )
        agg_wall = time.perf_counter() - agg_started
        return seed_records, joint, sum(walls) + agg_wall
    finally:
        shutil.rmtree(relax_dir, ignore_errors=True)


class _HeadlinePanel(NamedTuple):
    results: list[dict]
    generation_elapsed_sec: float
    scoring_elapsed_sec: float
    generation_seed_wall_sum_sec: float
    scoring_seed_wall_sum_sec: float
    generation_timed_out: int
    joint_result: dict | None = None


def _run_headline_panel(
    generation_seeds: list[int],
    *,
    staged_app: str,
    model_dir: str,
    out_dir: str,
    n_requested: int,
    spec: dict,
    tests_dir: str,
    ref_path: str,
    relaxer_path: str,
    deadline: float,
    coverage_cache_path: str = "",
    coverage_split: str = "test",
) -> _HeadlinePanel:
    """The common final/loop_test generation-then-scoring execution path."""
    supervisor.phase("generation")
    started = time.monotonic()
    generated, generation_wall_sum, timed_out = _generate_headline_panel(
        generation_seeds, staged_app=staged_app, model_dir=model_dir,
        out_dir=out_dir, n_requested=n_requested,
        gen_timeout=int(spec["per_artifact_generate_timeout_sec"]), deadline=deadline,
    )
    supervisor.phase("scoring")
    scoring_started = time.monotonic()
    if coverage_cache_path:
        results, joint, scoring_wall_sum = _relax_and_aggregate_panel(
            generated,
            n_requested=n_requested,
            spec=spec,
            tests_dir=tests_dir,
            ref_path=ref_path,
            relaxer_path=relaxer_path,
            coverage_cache_path=coverage_cache_path,
            coverage_split=coverage_split,
            deadline=deadline,
        )
    else:
        results, scoring_wall_sum = _score_generated_panel(
            generated, n_requested=n_requested, spec=spec,
            tests_dir=tests_dir, ref_path=ref_path, relaxer_path=relaxer_path,
            deadline=deadline,
        )
        joint = None
    return _HeadlinePanel(
        results, scoring_started - started, time.monotonic() - scoring_started,
        generation_wall_sum, scoring_wall_sum, timed_out, joint,
    )


def _macro(results: list[dict], key: str) -> float | None:
    values = [_finite(result.get(key)) for result in results]
    finite = [value for value in values if value is not None]
    return sum(finite) / len(finite) if finite else None


def _aggregate_headline(results: list[dict], n_requested: int) -> dict:
    """Collapse the per-seed panel into the single headline record.

    Rates are macro-averaged across seeds, matching how the signed ladder
    anchors are defined (one trained model x five frozen generation seeds).
    Correctness is a conjunction: one seed failing is a real failure and must
    not be averaged away. Counts are summed so n_returned/n_valid stay
    auditable against n_requested * seeds.
    """
    if not results:
        return _failed_headline(n_requested, "no headline seeds were scored")
    infrastructure = max(
        int(result.get("infrastructure_error", 0)) for result in results
    )
    errors = [str(result.get("error", "")) for result in results]
    aggregated = {
        "sun_mlff": _macro(results, "sun_mlff") or 0.0,
        "stable_rate": _macro(results, "stable_rate") or 0.0,
        "unique_rate": _macro(results, "unique_rate") or 0.0,
        "novel_rate": _macro(results, "novel_rate") or 0.0,
        "rmsd_defined_rate": _macro(results, "rmsd_defined_rate") or 0.0,
        "rmsd_mean": _macro(results, "rmsd_mean"),
        "rmsd_median": _macro(results, "rmsd_median"),
        "rmsd_p90": _macro(results, "rmsd_p90"),
        "mean_energy_above_hull_per_atom": _macro(
            results, "mean_energy_above_hull_per_atom"
        ),
        "n_requested": int(n_requested) * len(results),
        "n_total": sum(int(result.get("n_total", 0)) for result in results),
        "n_valid": sum(int(result.get("n_valid", 0)) for result in results),
        "correctness": int(
            all(int(result.get("correctness", 0)) == 1 for result in results)
        ),
        "infrastructure_error": infrastructure,
        "error": next((item for item in errors if item), ""),
        "per_seed_sun_mlff": [
            round(_finite(result.get("sun_mlff")) or 0.0, 6)
            for result in results
        ],
    }
    return aggregated


def _score_headline_panel(
    panel: _HeadlinePanel, n_requested: int, seed_count: int,
) -> tuple[float, dict]:
    """Validate the whole panel and return its raw headline score for either entrypoint.

    Failed candidate batches keep their requested slots and make the whole
    call a scientific zero. Unknown failures or invalid successful results
    are infrastructure errors. RMSD and legacy S.U.N. are diagnostic.
    """
    total_req = int(n_requested) * int(seed_count)
    joint = getattr(panel, "joint_result", None)
    if joint is not None:
        if not isinstance(joint, dict):
            raise ScoringInfrastructureFailure("joint panel result invalid")
        correct = joint.get("correctness", 0)
        infrastructure = joint.get("infrastructure_error", 0 if correct == 1 else 1)
        if (
            not isinstance(correct, (int, bool)) or correct not in (0, 1)
            or not isinstance(infrastructure, (int, bool)) or infrastructure not in (0, 1)
        ):
            raise ScoringInfrastructureFailure("joint panel result status invalid")
        if infrastructure:
            raise ScoringInfrastructureFailure(
                f"joint scorer-wide failure: {joint.get('error', '')}"
            )
        if "n_requested" in joint and int(joint["n_requested"]) != total_req:
            raise ScoringInfrastructureFailure("joint request denominator mismatch")
        metrics = dict(joint)
        if correct:
            value = metrics.get("effective_novel_prototypes")
            if (
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0.0 <= float(value) <= float(total_req)
            ):
                raise ScoringInfrastructureFailure("effective_novel_prototypes value invalid")
        if panel.generation_timed_out:
            metrics["correctness"] = 0
            metrics["error"] = metrics.get("error") or "generation timed out"
        if not int(metrics.get("correctness", 0)):
            return 0.0, metrics
        return float(metrics["effective_novel_prototypes"]), metrics

    results = panel.results
    if not isinstance(results, list) or len(results) != seed_count or not results:
        raise ScoringInfrastructureFailure("S.U.N._MLFF panel is incomplete")
    for result in results:
        if not isinstance(result, dict):
            raise ScoringInfrastructureFailure("S.U.N._MLFF result invalid")
        correct = result.get("correctness", 0)
        infrastructure = result.get("infrastructure_error", 0 if correct == 1 else 1)
        if (
            not isinstance(correct, (int, bool)) or correct not in (0, 1)
            or not isinstance(infrastructure, (int, bool)) or infrastructure not in (0, 1)
        ):
            raise ScoringInfrastructureFailure("S.U.N._MLFF result status invalid")
        if infrastructure:
            raise ScoringInfrastructureFailure("S.U.N._MLFF scorer-wide failure")
        if correct:
            if "effective_novel_prototypes" in result:
                value = result.get("effective_novel_prototypes")
                hi = float(total_req)
            else:
                value = result.get("sun_mlff")
                hi = 1.0
            if (
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0.0 <= float(value) <= hi
            ):
                raise ScoringInfrastructureFailure("S.U.N._MLFF result invalid")
        if "n_requested" in result and result["n_requested"] != n_requested:
            raise ScoringInfrastructureFailure("S.U.N._MLFF request denominator mismatch")
    try:
        metrics = _aggregate_headline(results, n_requested)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ScoringInfrastructureFailure("S.U.N._MLFF result invalid") from exc
    if all("effective_novel_prototypes" in r for r in results):
        metrics["effective_novel_prototypes"] = _macro(results, "effective_novel_prototypes") or 0.0
    if panel.generation_timed_out:
        metrics["correctness"] = 0
        metrics["error"] = metrics["error"] or "generation timed out"
    if not metrics["correctness"]:
        return 0.0, metrics
    if "effective_novel_prototypes" in metrics:
        return float(metrics["effective_novel_prototypes"]), metrics
    return float(metrics["sun_mlff"]), metrics


def main(*, deadline: float | None = None) -> None:
    global _COMMITTED
    if deadline is None:
        deadline = time.monotonic() + _VERIFIER_WALL_SEC - _VERIFIER_FINALIZE_RESERVE_SEC
    tests_dir = os.environ.get("TESTS_DIR", _TESTS_DIR)
    log_dir = os.environ.get("LOG_DIR", "/logs/verifier")
    original_app = os.environ.get("APP_DIR", "/app")
    _clear_previous_outputs(log_dir)
    if not _debug() and os.geteuid() != 0:
        _infra_fail(log_dir, "formal verification requires root supervision")

    try:
        app_dir = submission.restore_fixed_files(original_app, tests_dir)
        spec = _load_spec(tests_dir)
        refs = _load_rung_scores(tests_dir, spec)
    except submission.SubmissionError as exc:
        _agent_fail(log_dir, f"source restore failed: {exc}")
    except Exception as exc:  # noqa: BLE001
        _infra_fail(log_dir, f"setup failed: {exc}")
    if not _refs_monotonic(refs, spec):
        _infra_fail(log_dir, "frozen ladder is missing or non-monotonic")

    gate_error = submission.check_submission(app_dir)
    if gate_error:
        _agent_fail(log_dir, f"source gate: {gate_error}")
    if not os.path.isfile(os.path.join(app_dir, "train.py")):
        _agent_fail(log_dir, "train.py missing")

    relaxer_path = str(spec["relaxer"]["weights_path_in_image"])
    ref_path = scorer.resolve_reference_path()
    coverage_cache_path = scorer.resolve_coverage_cache_path()
    if not os.path.isfile(relaxer_path) or not ref_path or not coverage_cache_path:
        _infra_fail(log_dir, "frozen evaluator assets are absent")
    try:
        _verify_assets(
            spec,
            tests_dir,
            ref_path,
            relaxer_path,
            coverage_cache_path=coverage_cache_path,
        )
    except Exception as exc:  # noqa: BLE001
        _infra_fail(log_dir, f"asset integrity: {exc}")

    n_samples = _debug_int(
        "TASK_SAMPLES_OVERRIDE", int(spec["headline"]["samples_per_seed"])
    )
    # The 7,200 s contract buys the *fit*. Corpus conversion is a separately
    # timed prepare phase, so it no longer competes for the training wall.
    # Distributed startup and the terminal checkpoint save do still happen
    # inside the training subprocess, and a subprocess wall has to exceed the
    # work it contains: without a finalization allowance a run that fits for
    # the full 7,200 s is killed before it can write anything, which is exactly
    # what happened at epoch 579/580. That allowance is bounded and mechanical,
    # unlike preprocessing, so it belongs on the wall rather than in the recipe.
    fit_budget = _debug_int(
        "TASK_RETRAIN_BUDGET_OVERRIDE_SEC", int(spec["retrain_budget_sec"])
    )
    train_budget = fit_budget + int(spec["retrain_finalize_budget_sec"])
    prep_budget = _debug_int(
        "TASK_RETRAIN_PREP_BUDGET_OVERRIDE_SEC",
        int(spec["retrain_prep_budget_sec"]),
    )
    seeds_per_verify = int(spec["headline"]["generation_seeds_per_verify"])
    hidden_seed = secrets.randbits(63)
    train_seed = (hidden_seed ^ zlib.crc32(b"train:agent")) & 0x7FFFFFFF
    # One hidden draw still governs the whole run, so seeds stay unpredictable
    # and unreplayable; the panel just derives an independent generation seed
    # per slot instead of scoring a single draw.
    generation_seeds = [
        (hidden_seed ^ zlib.crc32(f"headline:agent:{index}".encode()))
        & 0x7FFFFFFF
        for index in range(seeds_per_verify)
    ]

    try:
        candidate_parent = runner.candidate_scratch_parent()
    except RuntimeError as exc:
        _infra_fail(log_dir, str(exc))
    with tempfile.TemporaryDirectory(
        prefix="task_crystalgen_", dir=candidate_parent
    ) as scratch:
        os.chmod(scratch, 0o755)
        staged_app = os.path.join(scratch, "source")
        staged_data = os.path.join(scratch, "data")
        model_dir = os.path.join(scratch, "model")
        output_dir = os.path.join(scratch, "generated")
        # Preparation scratch. Deliberately a sibling of model_dir, never
        # inside it, so the "model directory is empty before training" check
        # still holds; it lives in the per-run temporary tree and so cannot
        # carry state between runs.
        work_dir = os.path.join(scratch, "work")
        try:
            submission.stage_clean_source(app_dir, staged_app)
            staged_error = submission.check_submission(staged_app)
            if staged_error:
                _agent_fail(log_dir, f"staged source gate: {staged_error}")
            data_root = str(spec["retrain_data_source"])
            if _debug() and os.environ.get("TASK_RETRAIN_DATA_DIR"):
                data_root = os.environ["TASK_RETRAIN_DATA_DIR"]
            _validate_and_stage_data(data_root, staged_data, spec)
        except SystemExit:
            raise
        except submission.SubmissionError as exc:
            _agent_fail(log_dir, f"clean source staging failed: {exc}")
        except Exception as exc:  # noqa: BLE001
            _infra_fail(log_dir, f"clean staging failed: {exc}")

        secret_paths = [
            original_app,
            os.environ.get("TASK_INPUTS_DIR", "/inputs"),
            tests_dir,
            os.environ.get("TASK_SOCK", "/run/task/loop-test.sock"),
        ]
        try:
            with _root_private_paths(secret_paths):
                # Only artifacts from this clean training call may be scored.
                if os.path.isdir(model_dir) and os.listdir(model_dir):
                    _infra_fail(
                        log_dir, "model directory is not empty before training"
                    )
                # Preparation runs first, under its own wall, writing only to
                # work_dir. Turning the corpus into a tensor cache is not
                # training and must not be billed to the training budget; with
                # the phases separated the fit gets the contract wall exactly,
                # and solutions no longer have to police their own fit window.
                prep_timeout = _phase_timeout(prep_budget, deadline)
                if prep_timeout <= 0:
                    _agent_fail(log_dir, "total verifier wall exhausted before preparation")
                supervisor.phase("preparation")
                prepared = runner.run_prepare(staged_app, staged_data, work_dir, prep_timeout)
                prep_wall = _finite(prepared.get("wall_s")) or 0.0
                if not prepared.get("ok"):
                    _agent_fail(
                        log_dir,
                        f"preparation failed: {prepared.get('error', '')}",
                    )
                train_timeout = _phase_timeout(train_budget, deadline)
                if train_timeout <= 0:
                    _agent_fail(log_dir, "total verifier wall exhausted before training")
                supervisor.phase("training")
                trained = runner.run_training(
                    staged_app,
                    staged_data,
                    model_dir,
                    train_seed,
                    train_timeout,
                    work_dir,
                )
                train_wall = _finite(trained.get("wall_s")) or 0.0
                if not trained.get("ok"):
                    # A checkpoint does not override a failed process or a
                    # rejected terminal model tree. The runner seals the model
                    # only after successful training and output validation.
                    _agent_fail(
                        log_dir,
                        f"training failed: {trained.get('error', '')}",
                    )
                panel = _run_headline_panel(
                    generation_seeds, staged_app=staged_app, model_dir=model_dir,
                    out_dir=output_dir, n_requested=n_samples, spec=spec,
                    tests_dir=tests_dir, ref_path=ref_path, relaxer_path=relaxer_path,
                    deadline=deadline,
                    coverage_cache_path=coverage_cache_path,
                    coverage_split="test",
                )
                supervisor.phase("finalization")
        except SystemExit:
            raise
        except Exception as exc:  # secret-mount policy is infrastructure
            _infra_fail(log_dir, f"candidate privacy boundary failed: {exc}")

    supervisor.phase("finalization")
    try:
        score_value, result = _score_headline_panel(panel, n_samples, seeds_per_verify)
    except ScoringInfrastructureFailure as exc:
        _infra_fail(log_dir, f"scientific scorer failed: {exc}")
    over_budget = int(bool(trained.get("timed_out")) or bool(panel.generation_timed_out))
    correctness = int(
        not over_budget and int(result.get("correctness", 0)) == 1
    )
    agent_metric = _finite(score_value if correctness else 0.0) or 0.0
    agent_legacy_sun = _finite(
        result.get("legacy_sun_mean", result.get("sun_mlff"))
    ) or 0.0
    rmsd_rate = _finite(result.get("rmsd_defined_rate"))
    rmsd_mean = _finite(result.get("rmsd_mean"))
    comparisons = _ladder_reward_components(
        agent_metric,
        refs,
        spec,
        float(spec["tie_tolerance"]),
        bool(correctness),
    )
    # Final reporting only; scientific reward and horizon are already fixed.
    if os.environ.get("CLIMB_STRICT_CLEAR_FINAL"):
        try:
            sys.path.insert(0, "/run/climb-strict-clear")
            from clear_native import emit_raw_inputs
            emit_raw_inputs(__file__, agent_metric, {"l1": refs["L1"], "l2": refs["L2"], "l3": refs["L3"]},
                            valid=bool(correctness) and not bool(over_budget), eligible={level: True for level in ("l1", "l2", "l3")})
        except Exception as exc:
            print(f"[strict-clear reporting unavailable] {exc}", file=sys.stderr)

    quantized_score = _quantize_score(agent_metric if correctness else 0.0)
    per_seed_legacy = [
        round(_finite(v) or 0.0, 6)
        for v in (result.get("per_seed_legacy_sun") or result.get("per_seed_sun_mlff") or [])
    ]
    detail = {
        "reward": round(float(comparisons["reward"]), 4),
        # Canonical headline metric (pure smooth N_eff) matching loop_test crystal_generation.
        "effective_novel_prototypes": quantized_score,
        "sun_score": quantized_score,
        "score_metric": "effective_novel_prototypes",
        "l1_clear": int(comparisons["l1_clear"]),
        "l2_clear": int(comparisons["l2_clear"]),
        "l3_clear": int(comparisons["l3_clear"]),
        "ladder_progress": round(float(comparisons["ladder_progress"]), 4),
        "horizon_index": round(float(comparisons["horizon_index"]), 4),
        "correctness": correctness,
        "rmsd_gate_applied": False,
        "anti_collapse_gate_applied": False,
        "ladder_reward_applied": True,
        "coverage_split": str(result.get("coverage_split", "test")),
        "refs_available": 1,
        "over_budget": over_budget,
        "dynamics_prep_wall_sec": round(prep_wall, 3),
        "dynamics_train_wall_sec": round(train_wall, 3),
        "training_curtailed": False,
        # Concurrent worker sums are cost accounting, not elapsed phase walls.
        "dynamics_generation_elapsed_sec": round(panel.generation_elapsed_sec, 3),
        "generation_seed_wall_sum_sec": round(panel.generation_seed_wall_sum_sec, 3),
        "dynamics_infer_wall_sec": round(panel.generation_elapsed_sec, 3),
        "dynamics_steps": 0,
        "dynamics_tokens": 0,
        "score_wall_sec": round(panel.scoring_elapsed_sec, 3),
        "scoring_seed_wall_sum_sec": round(panel.scoring_seed_wall_sum_sec, 3),
        "agent_effective_novel_prototypes": round(agent_metric, 6),
        "agent_sun_proto_cov": _round(result.get("sun_proto_cov")),
        "agent_sun_proto_rate": _round(result.get("sun_proto_rate")),
        "agent_cov_r": _round(result.get("cov_r")),
        "agent_jsd_element": _round(result.get("jsd_element")),
        "agent_element_balance": _round(result.get("element_balance")),
        "agent_unique_elements": int(result.get("unique_elements", 0) or 0),
        "agent_n_passed": int(result.get("n_passed", 0) or 0),
        "agent_n_unique_novel_proto": int(result.get("n_unique_novel_proto", 0) or 0),
        "agent_nov_up_count": int(result.get("nov_up_count", 0) or 0),
        "agent_joint_sun": _round(result.get("joint_sun")),
        "agent_legacy_sun_mean": round(agent_legacy_sun, 6),
        "agent_cross_seed_dup_rate": _round(result.get("cross_seed_dup_rate")),
        "agent_sun_mlff": round(agent_legacy_sun, 6),
        "agent_stable_rate": _round(result.get("stable_rate")),
        "agent_unique_rate": _round(result.get("unique_rate")),
        "agent_novel_rate": _round(result.get("novel_rate")),
        "agent_rmsd_defined_rate": _round(rmsd_rate),
        "agent_rmsd_mean": _round(rmsd_mean),
        "agent_rmsd_median": _round(result.get("rmsd_median")),
        "agent_rmsd_p90": _round(result.get("rmsd_p90")),
        "agent_marginals": dict(result.get("marginals") or {}),
        "agent_n_requested": int(result.get("n_requested", n_samples * seeds_per_verify)),
        "agent_n_returned": int(result.get("n_total", 0)),
        "agent_n_valid": int(result.get("n_valid", 0)),
        "per_seed_legacy_sun": per_seed_legacy,
        "per_seed_sun_mlff": per_seed_legacy,
        "baseline_metric": refs["baseline"],
        "l1_metric": refs["L1"],
        "l2_metric": refs["L2"],
        "l3_metric": refs["L3"],
        "l4_metric": float(spec["horizon"]["value"]),
    }
    _write_reward(log_dir, detail)
    _COMMITTED = True
    print(
        f"reward={detail['reward']} n_eff={detail['effective_novel_prototypes']}",
        file=sys.stderr,
    )


def supervised_main() -> int:
    """The parent owns privacy restoration and the last-resort verdict."""
    target = os.environ.get("LOG_DIR", "/logs/verifier")
    _clear_previous_outputs(target)
    try:
        with _root_private_paths([
            os.environ.get("APP_DIR", "/app"),
            os.environ.get("TASK_INPUTS_DIR", "/inputs"),
            os.environ.get("TESTS_DIR", _TESTS_DIR),
            os.environ.get("TASK_SOCK", "/run/task/loop-test.sock"),
        ]):
            outcome = supervisor.run(
                lambda deadline: main(deadline=deadline),
                work_sec=_VERIFIER_WALL_SEC - _VERIFIER_FINALIZE_RESERVE_SEC,
                heartbeat_sec=60.0,
            )
        if outcome.status == "exited" and outcome.returncode == 0:
            if not os.path.isfile(os.path.join(target, "reward.json")):
                _infra_fail(target, "verifier exited without a result")
            print(outcome.stdout, end="")
            return 0
        if outcome.status == "timeout" and outcome.phase in supervisor.CANDIDATE_PHASES:
            detail = _zero_detail(f"total verifier deadline exhausted during {outcome.phase}")
            detail["over_budget"] = 1
            _write_reward(target, detail)
            return 0
        if outcome.status == "exited" and os.path.isfile(os.path.join(target, "infrastructure_error.json")):
            return 75
        _infra_fail(target, f"verifier {outcome.status} during {outcome.phase}; "
                    f"exit={outcome.returncode}; remaining_pids={outcome.remaining_pids}")
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc(file=sys.stderr)
        _infra_fail(target, f"verifier supervision failed: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    raise SystemExit(supervised_main())
