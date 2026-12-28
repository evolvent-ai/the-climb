#!/usr/bin/env python3
"""Materialize and verify the root-private MP-20 coverage/prototype pool.

Two build-time stages keep the 873 MB ``/inputs/reference_pool/reference_hull.gz``
layer untouched:

1. ``--mode stage-test`` (runs inside ``crystalgen_data_builder`` using only
   stdlib Python): copies the SHA-256-verified withheld ``test.csv`` into
   ``/inputs/coverage_pool/mp20_test.csv`` with mode ``0600``.
2. ``--mode build-cache`` (runs inside ``crystalgen_runtime_contract`` under
   ``/opt/crystalgen-sun-venv``): precomputes ``coverage_cache.pkl`` and
   ``manifest.json`` from visible ``train``/``val`` plus withheld ``test``,
   locking every file to ``0600`` inside a ``0700`` root-owned directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import pickle
import shutil
from pathlib import Path

MANIFEST_SCHEMA = "task.crystalgen_sun.coverage_pool_manifest.v1"
EXPECTED_TEST_ROWS = 9046


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _count_csv_rows(path: Path) -> int:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if not header or "cif" not in header:
            raise ValueError(f"CSV missing required header/'cif' column: {path}")
        return sum(1 for _ in reader)


def _load_prototype_metrics(module_path: Path):
    import sys

    module_name = "_task_prototype_metrics_build"
    spec = importlib.util.spec_from_file_location(module_name, str(module_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load prototype_metrics at {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def stage_test_csv(source: Path, output_dir: Path, expected_sha256: str, expected_rows: int) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"missing MP-20 test CSV: {source}")
    actual_sha = _sha256(source)
    if expected_sha256 and actual_sha != expected_sha256.lower():
        raise ValueError(f"test CSV SHA-256 mismatch: {actual_sha} != {expected_sha256}")
    rows = _count_csv_rows(source)
    if expected_rows > 0 and rows != expected_rows:
        raise ValueError(f"test CSV row count mismatch: {rows} != {expected_rows}")
    output_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(output_dir, 0o700)
    target = output_dir / "mp20_test.csv"
    shutil.copyfile(source, target)
    os.chmod(target, 0o600)
    print(f"[coverage_pool] staged {target} ({rows} rows, sha256={actual_sha[:16]}...)")


def build_cache(
    train_csv: Path,
    val_csv: Path,
    test_csv: Path,
    output_dir: Path,
    prototype_metrics_path: Path,
    *,
    expected_test_sha256: str = "",
    max_workers: int | None = None,
) -> None:
    for label, path in (("train", train_csv), ("val", val_csv), ("test", test_csv)):
        if not path.is_file():
            raise FileNotFoundError(f"missing {label} CSV: {path}")
    test_sha = _sha256(test_csv)
    if expected_test_sha256 and test_sha != expected_test_sha256.lower():
        raise ValueError(f"test CSV SHA-256 mismatch: {test_sha} != {expected_test_sha256}")
    train_sha = _sha256(train_csv)
    val_sha = _sha256(val_csv)

    pm = _load_prototype_metrics(prototype_metrics_path)
    cache = pm.build_coverage_cache(train_csv, val_csv, test_csv, max_workers=max_workers)

    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / "coverage_cache.pkl"
    tmp_cache = output_dir / "coverage_cache.pkl.tmp"
    with tmp_cache.open("wb") as handle:
        pickle.dump(cache, handle, protocol=4)
    os.chmod(tmp_cache, 0o600)
    tmp_cache.replace(cache_path)
    cache_sha = _sha256(cache_path)

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "cache_schema": cache["schema"],
        "cache_filename": "coverage_cache.pkl",
        "cache_sha256": cache_sha,
        "cache_bytes": int(cache_path.stat().st_size),
        "test_filename": test_csv.name,
        "test_csv_sha256": test_sha,
        "train_csv_sha256": train_sha,
        "val_csv_sha256": val_sha,
        "split_counts": cache["split_counts"],
        "valid_fp_counts": cache["valid_fp_counts"],
        "train_hprim_rep_count": cache["train_hprim_rep_count"],
        "train_af_anon_01_count": cache["train_af_anon_01_count"],
        "symprec": cache["symprec"],
        "prim_tol": cache["prim_tol"],
        "fallback_prim_tol": cache["fallback_prim_tol"],
    }
    manifest_path = output_dir / "manifest.json"
    tmp_manifest = output_dir / "manifest.json.tmp"
    tmp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp_manifest, 0o600)
    tmp_manifest.replace(manifest_path)
    os.chmod(output_dir, 0o700)
    print(
        f"[coverage_pool] built {cache_path} ({manifest['cache_bytes']} B, "
        f"reps={cache['train_hprim_rep_count']}, af_anon={cache['train_af_anon_01_count']}, "
        f"sha256={cache_sha[:16]}...)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare root-private MP-20 coverage pool")
    parser.add_argument("--mode", choices=("stage-test", "build-cache"), required=True)
    parser.add_argument("--source", type=Path, help="raw MP-20 test.csv (for stage-test)")
    parser.add_argument("--train-csv", type=Path, default=Path("/data/mp20/train/structures.csv"))
    parser.add_argument("--val-csv", type=Path, default=Path("/data/mp20/val/structures.csv"))
    parser.add_argument("--test-csv", type=Path, default=Path("/inputs/coverage_pool/mp20_test.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("/inputs/coverage_pool"))
    parser.add_argument(
        "--prototype-metrics",
        type=Path,
        default=Path("/opt/task_grader/pipeline/prototype_metrics.py"),
    )
    parser.add_argument("--expected-test-sha256", default="")
    parser.add_argument("--expected-rows", type=int, default=EXPECTED_TEST_ROWS)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    if args.mode == "stage-test":
        if args.source is None:
            parser.error("--source is required for --mode stage-test")
        stage_test_csv(args.source, args.output_dir, args.expected_test_sha256, args.expected_rows)
        return 0

    build_cache(
        args.train_csv,
        args.val_csv,
        args.test_csv,
        args.output_dir,
        args.prototype_metrics,
        expected_test_sha256=args.expected_test_sha256,
        max_workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
