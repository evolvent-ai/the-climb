#!/usr/bin/env python3
"""Build the agent-visible canonical MP-20 train/validation registry object.

Release input is a directory containing the three canonical CSV splits, either
as ``train.csv``/``val.csv``/``test.csv`` or as
``train/structures.csv``/``val/structures.csv``/``test/structures.csv``.
Every source CSV must contain the eleven approved upstream MP-20 fields.  The
four post-hoc descriptor/prediction fields added to the MatterGen export
(``azure_*``, ``larsen_score_2d`` and ``Si_100_mismatch``), plus the unnamed
CSV index, are deliberately discarded.  The released object contains only::

    train/structures.csv   # fixed eleven-column visible schema
    val/structures.csv     # fixed eleven-column visible schema
    manifest.json

The test split is read and hashed so split disjointness and the canonical
``27,136 / 9,047 / 9,046`` train/validation/test identity (45,229 rows total)
can be checked, but its rows are never released.

There is no implicit synthetic fallback.  Synthetic data is available only for
an explicitly requested ``--mode smoke --allow-synthetic`` run and is always
marked non-canonical in the manifest.

Byte identity is stronger than shape checks.  A source with the right total and
disjoint IDs is recorded as satisfying the structural constraints, but
``canonical_verified`` becomes true only when expected SHA-256 values for all
three source files were supplied and matched.  Expected hashes can be supplied
with ``--expected-sha256 SPLIT=HEX`` or a hash-pinned
``--expected-manifest``.  An unpinned manifest can still be used as a
consistency check, but cannot bootstrap its own source hashes into proof of
canonical identity.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import struct
from pathlib import Path
from typing import Iterable


CANONICAL_SPLIT_ROWS = {"train": 27_136, "val": 9_047, "test": 9_046}
CANONICAL_TOTAL_ROWS = sum(CANONICAL_SPLIT_ROWS.values())
SPLITS = ("train", "val", "test")
RELEASED_SPLITS = ("train", "val")
RELEASED_COLUMNS = (
    "material_id",
    "formation_energy_per_atom",
    "dft_band_gap",
    "pretty_formula",
    "e_above_hull",
    "elements",
    "cif",
    "spacegroup_number",
    "dft_bulk_modulus",
    "dft_poisson_ratio",
    "dft_mag_density",
)
REQUIRED_NONEMPTY_COLUMNS = RELEASED_COLUMNS[:8]
OPTIONAL_SPARSE_COLUMNS = RELEASED_COLUMNS[8:]
NUMERIC_COLUMNS = (
    "formation_energy_per_atom",
    "dft_band_gap",
    "e_above_hull",
    "spacegroup_number",
    "dft_bulk_modulus",
    "dft_poisson_ratio",
    "dft_mag_density",
)
EXCLUDED_SOURCE_COLUMNS = (
    "",
    "azure_bulk_modulus",
    "azure_band_gap",
    "larsen_score_2d",
    "Si_100_mismatch",
)
MANIFEST_SCHEMA = json.loads(Path(os.environ.get("TASK_CRYSTAL_CONTRACT", "/opt/task_contracts/crystal.json")).read_text())["visible_schema"]
REGISTRY_FILES = ("manifest.json", "train/structures.csv", "val/structures.csv")


def sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def registry_content_revision(root: str | os.PathLike[str]) -> str:
    """Return the reproducible data-pool content digest for a built registry.

    Files are traversed by UTF-8 POSIX path.  Each record contributes
    ``path || NUL || uint64_be(size) || bytes``; transient host metadata and
    filesystem mtimes therefore cannot change the revision.
    """
    root_path = Path(root).expanduser().resolve()
    actual = sorted(
        path.relative_to(root_path).as_posix()
        for path in root_path.rglob("*")
        if path.is_file()
    )
    expected = sorted(REGISTRY_FILES)
    if actual != expected:
        raise ValueError(
            f"registry content must contain exactly {expected}; got {actual}"
        )
    digest = hashlib.sha256()
    for relative in actual:
        path = root_path / relative
        size = path.stat().st_size
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(struct.pack(">Q", size))
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _rows_sha256(rows: Iterable[dict[str, str]]) -> str:
    """Digest an in-memory synthetic source without pretending it is a file."""
    h = hashlib.sha256()
    for row in rows:
        for column in RELEASED_COLUMNS:
            h.update(row[column].encode("utf-8"))
            h.update(b"\0")
    return h.hexdigest()


def _resolve_split_file(source_dir: Path, split: str) -> Path:
    candidates = (
        source_dir / f"{split}.csv",
        source_dir / split / "structures.csv",
    )
    found = [p for p in candidates if p.is_file()]
    if not found:
        expected = " or ".join(str(p) for p in candidates)
        raise FileNotFoundError(f"missing {split!r} source CSV; expected {expected}")
    if len(found) > 1:
        raise ValueError(
            f"ambiguous {split!r} source: both supported layouts are present: "
            + ", ".join(str(p) for p in found)
        )
    return found[0]


def _read_split(path: Path, split: str) -> tuple[list[dict[str, str]], list[str]]:
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        if len(fields) != len(set(fields)):
            raise ValueError(f"{path}: duplicate CSV column names")
        missing = [name for name in RELEASED_COLUMNS if name not in fields]
        if missing:
            raise ValueError(f"{path}: missing required columns {missing}")
        for line_no, row in enumerate(reader, start=2):
            released = {
                column: "" if row.get(column) is None else str(row[column])
                for column in RELEASED_COLUMNS
            }
            material_id = released["material_id"].strip()
            for column in REQUIRED_NONEMPTY_COLUMNS:
                if not released[column].strip():
                    raise ValueError(
                        f"{path}:{line_no}: empty required column {column!r} "
                        f"for {material_id or '<missing-id>'!r}"
                    )
            for column in NUMERIC_COLUMNS:
                raw = released[column].strip()
                if not raw and column in OPTIONAL_SPARSE_COLUMNS:
                    continue
                try:
                    value = float(raw)
                except ValueError as exc:
                    raise ValueError(
                        f"{path}:{line_no}: non-numeric {column}={raw!r}"
                    ) from exc
                if not math.isfinite(value):
                    raise ValueError(
                        f"{path}:{line_no}: non-finite {column}={raw!r}"
                    )
                if column == "spacegroup_number" and not (
                    value.is_integer() and 1 <= value <= 230
                ):
                    raise ValueError(
                        f"{path}:{line_no}: invalid spacegroup_number={raw!r}"
                    )
            if material_id in seen:
                raise ValueError(
                    f"{path}:{line_no}: duplicate material_id {material_id!r} "
                    f"within {split}"
                )
            seen.add(material_id)
            rows.append(released)
    if not rows:
        raise ValueError(f"{path}: split {split!r} is empty")
    return rows, fields


def _validate_split_ids(
    rows_by_split: dict[str, list[dict[str, str]]], *, require_canonical_total: bool
) -> tuple[int, bool]:
    ids = {
        split: {row["material_id"] for row in rows_by_split[split]}
        for split in SPLITS
    }
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1 :]:
            overlap = ids[left] & ids[right]
            if overlap:
                examples = sorted(overlap)[:5]
                raise ValueError(
                    f"source split IDs are not disjoint: {left}/{right} share "
                    f"{len(overlap)} IDs (examples: {examples})"
                )
    total = sum(len(rows_by_split[split]) for split in SPLITS)
    counts = {split: len(rows_by_split[split]) for split in SPLITS}
    split_counts_are_canonical = counts == CANONICAL_SPLIT_ROWS
    total_is_canonical = total == CANONICAL_TOTAL_ROWS and split_counts_are_canonical
    if require_canonical_total and not total_is_canonical:
        raise ValueError(
            "canonical MP-20 split identity must be exactly "
            f"{CANONICAL_SPLIT_ROWS} ({CANONICAL_TOTAL_ROWS} total rows); "
            f"got {counts} ({total} total rows)"
        )
    return total, total_is_canonical


def _write_visible_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=RELEASED_COLUMNS, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def _non_null_counts(rows: list[dict[str, str]]) -> dict[str, int]:
    return {
        column: sum(bool(row[column].strip()) for row in rows)
        for column in RELEASED_COLUMNS
    }


def _manifest_split_node(data: dict, split: str) -> dict:
    node = data.get("splits", {}).get(split, {}) if isinstance(data, dict) else {}
    return node if isinstance(node, dict) else {}


def _expected_source_value(data: dict, split: str, key: str):
    node = _manifest_split_node(data, split)
    source = node.get("source")
    if isinstance(source, dict) and key in source:
        return source.get(key)
    # Also accept a compact expected manifest:
    # {"splits": {"train": {"sha256": "...", "row_count": 123}}}
    return node.get(key)


def _expected_output_value(data: dict, split: str, key: str):
    node = _manifest_split_node(data, split)
    output = node.get("output")
    return output.get(key) if isinstance(output, dict) else None


def _parse_expected_hashes(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"expected SPLIT=SHA256, got {item!r}")
        split, digest = item.split("=", 1)
        split, digest = split.strip(), digest.strip().lower()
        if split not in SPLITS:
            raise ValueError(f"unknown split in --expected-sha256: {split!r}")
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ValueError(f"invalid SHA-256 for {split}: {digest!r}")
        if split in out and out[split] != digest:
            raise ValueError(f"conflicting expected SHA-256 values for {split}")
        out[split] = digest
    return out


def _load_expected_manifest(path: str | None) -> dict:
    if not path:
        return {}
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("expected manifest must be a JSON object")
    return data


def _synthetic_cif(index: int) -> str:
    # A small, parser-friendly P1 cell.  It is intentionally a smoke fixture,
    # not a physically meaningful or canonical benchmark record.
    a = 3.0 + (index % 7) * 0.01
    return (
        f"data_smoke_{index}\n"
        "_symmetry_space_group_name_H-M 'P 1'\n"
        f"_cell_length_a {a:.2f}\n"
        f"_cell_length_b {a:.2f}\n"
        f"_cell_length_c {a:.2f}\n"
        "_cell_angle_alpha 90\n"
        "_cell_angle_beta 90\n"
        "_cell_angle_gamma 90\n"
        "loop_\n"
        "_atom_site_label\n"
        "_atom_site_type_symbol\n"
        "_atom_site_fract_x\n"
        "_atom_site_fract_y\n"
        "_atom_site_fract_z\n"
        "Na1 Na 0 0 0\n"
    )


def _synthetic_splits(total: int, seed: int) -> dict[str, list[dict[str, str]]]:
    if total < 3:
        raise ValueError("synthetic smoke total must be at least 3")
    n_train = max(1, int(total * 0.6))
    n_val = max(1, int(total * 0.2))
    if n_train + n_val >= total:
        n_val = 1
        n_train = total - 2
    counts = {"train": n_train, "val": n_val, "test": total - n_train - n_val}
    out: dict[str, list[dict[str, str]]] = {}
    cursor = 0
    for split in SPLITS:
        rows = []
        for _ in range(counts[split]):
            rows.append(
                {
                    "material_id": f"smoke-{seed}-{split}-{cursor}",
                    "formation_energy_per_atom": "-1.0",
                    "dft_band_gap": "0.0",
                    "pretty_formula": "Na",
                    "e_above_hull": "0.0",
                    "elements": "['Na']",
                    "cif": _synthetic_cif(cursor),
                    "spacegroup_number": "1.0",
                    "dft_bulk_modulus": "",
                    "dft_poisson_ratio": "",
                    "dft_mag_density": "0.0",
                }
            )
            cursor += 1
        out[split] = rows
    return out


def build_registry(
    *,
    output_dir: str,
    source_dir: str | None,
    mode: str = "release",
    allow_synthetic: bool = False,
    synthetic_total: int = 12,
    seed: int = 20240519,
    expected_manifest_path: str | None = None,
    expected_manifest_sha256: str | None = None,
    expected_sha256: dict[str, str] | None = None,
    require_canonical_verified: bool = False,
) -> dict:
    """Build the visible registry object and return its manifest."""
    if mode == "visible":  # backward-compatible name; semantics are release.
        mode = "release"
    if mode not in {"release", "smoke"}:
        raise ValueError(f"unsupported mode: {mode!r}")
    if allow_synthetic and mode != "smoke":
        raise ValueError("--allow-synthetic is legal only with --mode smoke")

    if expected_manifest_sha256 and not expected_manifest_path:
        raise ValueError("--expected-manifest-sha256 requires --expected-manifest")
    expected_manifest_pinned = False
    if expected_manifest_path and expected_manifest_sha256:
        expected_manifest_sha256 = str(expected_manifest_sha256).strip().lower()
        if len(expected_manifest_sha256) != 64 or any(
            ch not in "0123456789abcdef" for ch in expected_manifest_sha256
        ):
            raise ValueError("invalid --expected-manifest-sha256")
        actual_manifest_sha256 = sha256_file(expected_manifest_path)
        if actual_manifest_sha256 != expected_manifest_sha256:
            raise ValueError(
                "expected manifest SHA-256 mismatch: expected "
                f"{expected_manifest_sha256}, got {actual_manifest_sha256}"
            )
        expected_manifest_pinned = True

    expected_manifest = _load_expected_manifest(expected_manifest_path)
    expected_hashes: dict[str, str] = {}
    authoritative_expected_splits: set[str] = set()
    for split, raw_digest in dict(expected_sha256 or {}).items():
        if split not in SPLITS:
            raise ValueError(f"unknown expected-hash split: {split!r}")
        digest = str(raw_digest).strip().lower()
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ValueError(f"invalid expected SHA-256 for {split}: {digest!r}")
        expected_hashes[split] = digest
        authoritative_expected_splits.add(split)
    for split in SPLITS:
        from_manifest = _expected_source_value(expected_manifest, split, "sha256")
        if from_manifest is not None:
            digest = str(from_manifest).strip().lower()
            if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
                raise ValueError(
                    f"invalid source SHA-256 for {split} in expected manifest: {digest!r}"
                )
            if split in expected_hashes and expected_hashes[split] != digest:
                raise ValueError(f"CLI and expected manifest disagree for {split} SHA-256")
            expected_hashes[split] = digest
            if expected_manifest_pinned:
                authoritative_expected_splits.add(split)

    if expected_manifest.get("canonical_verified") is True and set(expected_hashes) != set(SPLITS):
        raise ValueError(
            "expected manifest claims canonical_verified but does not provide source "
            "SHA-256 values for train, val, and test"
        )

    rows_by_split: dict[str, list[dict[str, str]]]
    source_info: dict[str, dict]
    source_kind: str
    if source_dir:
        root = Path(source_dir).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"source directory does not exist: {root}")
        rows_by_split, source_info = {}, {}
        for split in SPLITS:
            path = _resolve_split_file(root, split)
            rows, source_columns = _read_split(path, split)
            digest = sha256_file(path)
            rows_by_split[split] = rows
            source_info[split] = {
                # Registry manifests must be reproducible across build hosts;
                # never seal a transient absolute staging path into the object.
                "path": str(path.relative_to(root)),
                "row_count": len(rows),
                "sha256": digest,
                "columns": source_columns,
            }
        source_kind = "csv_splits"
    else:
        if mode != "smoke" or not allow_synthetic:
            raise ValueError(
                "release requires --source-dir (or TASK_MP20_SOURCE_DIR); synthetic "
                "data is available only with --mode smoke --allow-synthetic"
            )
        rows_by_split = _synthetic_splits(int(synthetic_total), int(seed))
        source_info = {
            split: {
                "path": None,
                "row_count": len(rows_by_split[split]),
                "sha256": _rows_sha256(rows_by_split[split]),
                "synthetic": True,
            }
            for split in SPLITS
        }
        source_kind = "synthetic_smoke"

    total_rows, total_is_canonical = _validate_split_ids(
        rows_by_split, require_canonical_total=(mode == "release")
    )

    # Validate every supplied expectation; expectations are evidence, not labels.
    for split in SPLITS:
        expected_count = _expected_source_value(expected_manifest, split, "row_count")
        if expected_count is not None and int(expected_count) != source_info[split]["row_count"]:
            raise ValueError(
                f"{split} source row-count mismatch: expected {int(expected_count)}, "
                f"got {source_info[split]['row_count']}"
            )
        expected_digest = expected_hashes.get(split)
        if expected_digest is not None:
            if len(expected_digest) != 64 or any(
                ch not in "0123456789abcdef" for ch in expected_digest
            ):
                raise ValueError(f"invalid expected SHA-256 for {split}: {expected_digest!r}")
            if expected_digest != source_info[split]["sha256"]:
                raise ValueError(
                    f"{split} source SHA-256 mismatch: expected {expected_digest}, "
                    f"got {source_info[split]['sha256']}"
                )
    expected_total = expected_manifest.get("total_source_rows")
    if expected_total is not None and int(expected_total) != total_rows:
        raise ValueError(
            f"source total mismatch: expected {int(expected_total)}, got {total_rows}"
        )

    canonical_bytes_verified = (
        mode == "release"
        and source_kind == "csv_splits"
        and authoritative_expected_splits == set(SPLITS)
    )
    canonical_constraints_verified = (
        mode == "release" and source_kind == "csv_splits" and total_is_canonical
    )
    canonical_verified = canonical_constraints_verified and canonical_bytes_verified
    if require_canonical_verified and not canonical_verified:
        raise ValueError(
            "canonical verification was required, but expected source SHA-256 values "
            "for all three splits were not supplied directly (or through a hash-pinned "
            "expected manifest) and matched"
        )

    out = Path(output_dir).expanduser().resolve()
    # Registry construction must be transactional with respect to a fresh
    # destination. Reusing a non-empty directory could retain an old property
    # file or withheld split even if the newly written CSVs use the approved projection.
    if out.exists() and any(out.iterdir()):
        raise ValueError(
            f"output directory must be empty before registry construction: {out}"
        )
    out.mkdir(parents=True, exist_ok=True)

    output_info: dict[str, dict] = {}
    for split in RELEASED_SPLITS:
        path = out / split / "structures.csv"
        _write_visible_csv(path, rows_by_split[split])
        output_info[split] = {
            "path": str(path.relative_to(out)),
            "row_count": len(rows_by_split[split]),
            "sha256": sha256_file(path),
            "columns": list(RELEASED_COLUMNS),
            "non_null_counts": _non_null_counts(rows_by_split[split]),
        }
        expected_output_hash = _expected_output_value(expected_manifest, split, "sha256")
        if expected_output_hash is not None and str(expected_output_hash) != output_info[split]["sha256"]:
            raise ValueError(
                f"{split} output SHA-256 mismatch: expected {expected_output_hash}, "
                f"got {output_info[split]['sha256']}"
            )

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "mode": mode,
        "source_kind": source_kind,
        "canonical_total_rows_expected": CANONICAL_TOTAL_ROWS,
        "canonical_split_rows_expected": dict(CANONICAL_SPLIT_ROWS),
        "total_source_rows": total_rows,
        "split_ids_disjoint_verified": True,
        "canonical_constraints_verified": canonical_constraints_verified,
        "canonical_bytes_verified": canonical_bytes_verified,
        "canonical_verified": canonical_verified,
        "verification_note": (
            "canonical_verified requires the exact 27136/9047/9046 split counts, "
            "45229 total rows, disjoint split IDs, and matching expected SHA-256 "
            "values for all three source files; counts and disjointness alone never "
            "establish canonical byte identity"
        ),
        "released_splits": list(RELEASED_SPLITS),
        "withheld_splits": ["test"],
        "released_columns": list(RELEASED_COLUMNS),
        "property_columns_released": True,
        "core_structure_columns": ["material_id", "cif"],
        "released_structure_metadata_columns": [
            "pretty_formula",
            "elements",
            "spacegroup_number",
        ],
        "released_property_columns": [
            "formation_energy_per_atom",
            "dft_band_gap",
            "e_above_hull",
            "dft_bulk_modulus",
            "dft_poisson_ratio",
            "dft_mag_density",
        ],
        "column_documentation": "/app/MP20_COLUMNS.md",
        "sparse_columns": list(OPTIONAL_SPARSE_COLUMNS),
        "excluded_source_columns": list(EXCLUDED_SOURCE_COLUMNS),
        "column_selection_policy": (
            "preserve original CDVAE MP-20 semantic columns plus the three "
            "MatterGen-release fields derived from existing Materials Project "
            "DFT records; exclude the unnamed index and Azure/Larsen/Si(100) "
            "post-hoc enrichments"
        ),
        "missing_value_policy": (
            "preserve empty source cells exactly; no imputation, sentinel value, "
            "or zero fill"
        ),
        "label_policy": {
            "train": "may_be_used_for_training_or_auxiliary_supervision",
            "val": "validation_and_model_selection_only_no_fitting",
            "test": "withheld",
        },
        "reference_anchor_policy": {
            "L1": "released_labels_available_but_property_head_disabled",
            "L2": "released_labels_available_but_data_module_properties_empty",
        },
        "split_usage": {
            "train": "optimization_and_visible_metadata_fitting",
            "val": "validation_and_model_selection_only_no_gradient_or_prior_fitting",
            # Retain the signed visible-v3 manifest wording.  The test rows are
            # read only to attest the canonical split identity and are never
            # emitted; "zero_weight" means they cannot affect task reward.
            "test": "withheld_zero_weight_dashboard_reference_only",
        },
        "expected_manifest": str(Path(expected_manifest_path).resolve())
        if expected_manifest_path
        else None,
        "expected_manifest_sha256": expected_manifest_sha256,
        "expected_manifest_pinned": expected_manifest_pinned,
        "splits": {
            split: {
                "source": source_info[split],
                "output": output_info.get(split),
            }
            for split in SPLITS
        },
    }
    manifest_path = out / "manifest.json"
    tmp_manifest = manifest_path.with_name(manifest_path.name + ".tmp")
    with tmp_manifest.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp_manifest, manifest_path)
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument(
        "--source-dir",
        default=os.environ.get("TASK_MP20_SOURCE_DIR"),
        help="directory containing canonical train/val/test CSVs",
    )
    ap.add_argument(
        "--mode",
        choices=["release", "smoke", "visible"],
        default="release",
        help="'visible' is a deprecated alias for release",
    )
    ap.add_argument("--seed", type=int, default=20240519, help="synthetic smoke seed only")
    ap.add_argument("--allow-synthetic", action="store_true")
    ap.add_argument("--synthetic-total", type=int, default=12)
    ap.add_argument("--expected-manifest")
    ap.add_argument(
        "--expected-manifest-sha256",
        help="pin the expected manifest itself before its hashes count as canonical evidence",
    )
    ap.add_argument(
        "--expected-sha256",
        action="append",
        default=[],
        metavar="SPLIT=HEX",
        help="expected source digest; repeat for train, val, and test",
    )
    ap.add_argument(
        "--require-canonical-verified",
        action="store_true",
        help="fail unless all three expected source digests were supplied and matched",
    )
    args = ap.parse_args()
    manifest = build_registry(
        output_dir=args.output_dir,
        source_dir=args.source_dir,
        mode=args.mode,
        allow_synthetic=bool(args.allow_synthetic),
        synthetic_total=int(args.synthetic_total),
        seed=int(args.seed),
        expected_manifest_path=args.expected_manifest,
        expected_manifest_sha256=args.expected_manifest_sha256,
        expected_sha256=_parse_expected_hashes(args.expected_sha256),
        require_canonical_verified=bool(args.require_canonical_verified),
    )
    print(json.dumps({
        "output_dir": str(Path(args.output_dir).resolve()),
        "total_source_rows": manifest["total_source_rows"],
        "canonical_verified": manifest["canonical_verified"],
        "registry_revision": "sha256:" + registry_content_revision(args.output_dir),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
