"""PL2-compatible worker for the pinned CDVAE owner reference.

This is an implementation adapter, not a fork of the scientific model.  It
instantiates the upstream DimeNet++/GemNet CDVAE from random initialization,
ports only its training loop to Lightning 2, and substitutes a structure-only
target required by the task corpus.  The official upstream runner is tied to
Lightning 1.x arguments and is therefore not called.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import stat
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path
from types import MethodType
from typing import Any, Mapping

# ---------------------------------------------------------------------------
# Reference contract (merged from the former reference_contract.py).
#
# Fail-closed constants and input checks for the owner-side L1 reference.
# This section deliberately has no scientific-stack imports.  The CPU
# contract tests can therefore exercise the corpus, source, budget, and
# hardware boundary without pretending to have run CDVAE itself.
# ---------------------------------------------------------------------------

CDVAE_COMMIT = "f857f598d6f6cca5dc1ea0582d228f12dcc2c2ea"
CDVAE_REPOSITORY = "https://github.com/txie-93/cdvae"
DEFAULT_CDVAE_ROOT = "/opt/task_grader/cdvae"
# solve.sh vendors the sanitized export next to this module (see install_cdvae_vendor);
# the clean rerun stages that directory with the rest of the text source.
VENDORED_CDVAE_DIRNAME = "cdvae_vendor"
CDVAE_SOURCE_MARKER = "task_source.json"
CDVAE_TREE_SHA256 = "852de2482734ebfdc7d3903d83446beab815a8cb8d72afd6810e326487055c82"
FORBIDDEN_WEIGHT_SUFFIXES = frozenset(
    {
        ".bin",
        ".ckpt",
        ".h5",
        ".hdf5",
        ".joblib",
        ".npy",
        ".npz",
        ".onnx",
        ".pickle",
        ".pkl",
        ".pt",
        ".pth",
        ".safetensors",
    }
)

VISIBLE_SCHEMA = json.loads(Path(os.environ.get("TASK_CRYSTAL_CONTRACT", "/opt/task_contracts/crystal.json")).read_text())["visible_schema"]
EXPECTED_SPLIT_ROWS = {"train": 27_136, "val": 9_047}
RELEASED_COLUMNS = [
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
]
REQUIRED_NONEMPTY_COLUMNS = set(RELEASED_COLUMNS[:8])

PACKAGING_RESERVE_SEC = 180
FIT_BUDGET_SEC = 7_200
# Sanity ceiling on the wall the verifier may hand over, expressed against the
# training contract instead of as a bare constant: the outer wall is the
# 7,200 s fit budget plus a data-preparation allowance, never a second fit.
MAX_RETRAIN_BUDGET_SEC = 2 * FIT_BUDGET_SEC
FORMAL_DEVICES = 4
BATCH_SIZE_PER_DEVICE = 64
GLOBAL_BATCH_SIZE = FORMAL_DEVICES * BATCH_SIZE_PER_DEVICE
MAX_EPOCHS = 1_000
TEACHER_FORCING_MAX_EPOCH = 500
CHECK_VAL_EVERY_N_EPOCH = 5
TOTAL_PARAMETER_COUNT = 4_920_414
TRAINABLE_PARAMETER_COUNT = 4_920_297
NONTRAINABLE_PARAMETER_COUNT = 117
GPU_CONTRACT = "exactly_4_visible_cuda_devices_no_model_restriction"
FIT_CLOCK_BOUNDARY = (
    "first_synchronized_completed_optimizer_step_at_or_after_cutoff"
)

STRUCTURE_PROPERTY = "scaled_lattice"
PREDICT_PROPERTY = False
PROPERTY_LOSS_WEIGHT = 0.0
GEMNET_SCALE_ARTIFACT = "gemnet_scale.json"
GEMNET_SCALE_PLACEHOLDER = "__TASK_L1_MODEL_DIR__/gemnet_scale.json"
GEMNET_SCALE_POLICY = "fresh_unfitted_unit_scales"
GEMNET_SCALE_COUNT = 17

TRAINING_RECEIPT_SCHEMA = "task.crystalgen_sun.l1_training_receipt.v2"
RUNTIME_RESULT_SCHEMA = "task.crystalgen_sun.l1_cdvae_runtime.v2"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def retrain_budget_sec(environ: Mapping[str, str] | None = None) -> int:
    env = os.environ if environ is None else environ
    raw = env.get("TASK_RETRAIN_BUDGET_SEC", str(MAX_RETRAIN_BUDGET_SEC))
    try:
        requested = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("TASK_RETRAIN_BUDGET_SEC must be an integer") from exc
    budget = min(requested, MAX_RETRAIN_BUDGET_SEC)
    if budget <= PACKAGING_RESERVE_SEC + 60:
        raise ValueError("training budget leaves no time for fit plus packaging")
    return budget


def require_four_cuda_devices(torch_module: Any | None = None) -> list[str]:
    if torch_module is None:
        import torch as torch_module  # lazy: CPU tests pass a small fake

    cuda = torch_module.cuda
    if not bool(cuda.is_available()) or int(cuda.device_count()) != FORMAL_DEVICES:
        raise RuntimeError(
            "formal L1 reproduction requires exactly four visible CUDA devices"
        )
    names = [str(cuda.get_device_name(index)).strip() for index in range(FORMAL_DEVICES)]
    if any(not name for name in names):
        raise RuntimeError("formal L1 reproduction observed an unnamed CUDA device")
    return names


def sanitized_tree_sha256(root: Path) -> str:
    """Hash source files, excluding interpreter-generated bytecode caches."""
    digest = hashlib.sha256()
    files: list[tuple[str, Path]] = []
    for path in root.rglob("*"):
        relative = path.relative_to(root).as_posix()
        relative_parts = Path(relative).parts
        if "__pycache__" in relative_parts or path.suffix in {".pyc", ".pyo"}:
            continue
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode):
            raise RuntimeError(f"sanitized CDVAE export contains a non-regular file: {relative}")
        if relative == CDVAE_SOURCE_MARKER:
            continue
        files.append((relative, path))
    for relative, path in sorted(files):
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


def _reject_forbidden_source_artifacts(root: Path) -> None:
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        parts = relative.parts
        relative_posix = relative.as_posix()
        if ".git" in parts:
            raise RuntimeError("sanitized CDVAE export must not contain .git metadata")
        if parts and parts[0] == "data":
            raise RuntimeError("sanitized CDVAE export must not contain upstream data/")
        if "prop_models" in parts:
            raise RuntimeError("sanitized CDVAE export must not contain prop_models/")
        if relative_posix == "cdvae/common/test_data.csv":
            raise RuntimeError(
                "sanitized CDVAE export must not contain cdvae/common/test_data.csv"
            )
        if relative_posix == "cdvae/common/data_utils_test.py":
            raise RuntimeError(
                "sanitized CDVAE export must not contain cdvae/common/data_utils_test.py"
            )
        if relative_posix == "cdvae/common/constants.py":
            raise RuntimeError(
                "sanitized CDVAE export must not contain cdvae/common/constants.py"
            )
        if relative_posix == "cdvae/pl_modules/gemnet/gemnet-dT.json":
            raise RuntimeError(
                "sanitized CDVAE export must not contain the externally fitted "
                "gemnet-dT.json scale factors"
            )
        if path.is_file() and path.suffix.lower() == ".csv":
            raise RuntimeError(
                f"sanitized CDVAE export must not contain any CSV: {relative_posix}"
            )
        if path.is_file() and path.suffix.lower() in FORBIDDEN_WEIGHT_SUFFIXES:
            raise RuntimeError(
                f"sanitized CDVAE export contains a forbidden weight artifact: "
                f"{relative_posix}"
            )


def _cdvae_root_candidates(path: "str | os.PathLike[str] | None") -> "list[Path]":
    """Where the sanitized export may live, most specific first: an explicit
    argument, TASK_CDVAE_ROOT, the copy solve.sh vendors beside this module, then
    the legacy grader-side path."""
    if path:
        return [Path(path).expanduser()]
    explicit = os.environ.get("TASK_CDVAE_ROOT")
    if explicit:
        return [Path(explicit).expanduser()]
    return [
        Path(__file__).resolve().parent / VENDORED_CDVAE_DIRNAME,
        Path(DEFAULT_CDVAE_ROOT),
    ]


def verify_cdvae_root(path: str | os.PathLike[str] | None = None) -> Path:
    """Require the exact source-only export used by the L1 definition."""
    candidates = _cdvae_root_candidates(path)
    root = next((item.resolve() for item in candidates if item.is_dir()), None)
    if root is None:
        raise FileNotFoundError(
            "pinned CDVAE source tree not found; looked in "
            + ", ".join(str(item) for item in candidates)
        )
    required = (
        root / "conf" / "default.yaml",
        root / "conf" / "data" / "mp_20.yaml",
        root / "conf" / "model" / "vae.yaml",
        root / "cdvae" / "pl_modules" / "model.py",
    )
    if not all(item.is_file() for item in required):
        raise FileNotFoundError(f"pinned CDVAE source tree is missing or incomplete: {root}")
    marker_path = root / CDVAE_SOURCE_MARKER
    if not marker_path.is_file() or marker_path.is_symlink():
        raise FileNotFoundError(f"sanitized CDVAE source marker missing: {marker_path}")
    with marker_path.open("r", encoding="utf-8") as handle:
        marker = json.load(handle)
    export_policy = marker.get("export_policy")
    if (
        str(marker.get("upstream_url", "")).rstrip("/") != CDVAE_REPOSITORY
        or str(marker.get("upstream_commit", "")).lower() != CDVAE_COMMIT
        or str(marker.get("tree_sha256", "")).lower() != CDVAE_TREE_SHA256
        or not isinstance(export_policy, (str, list, dict))
        or not export_policy
    ):
        raise RuntimeError("CDVAE source marker does not match the frozen sanitized export")
    _reject_forbidden_source_artifacts(root)
    observed_digest = sanitized_tree_sha256(root)
    if observed_digest != CDVAE_TREE_SHA256:
        raise RuntimeError(
            "sanitized CDVAE source tree digest mismatch: "
            f"expected {CDVAE_TREE_SHA256}, observed {observed_digest}"
        )
    return root


def _load_split_ids(path: Path, expected_rows: int) -> set[str]:
    ids: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != RELEASED_COLUMNS:
            raise ValueError(
                f"{path} must have exactly the columns {RELEASED_COLUMNS}; "
                f"observed {reader.fieldnames}"
            )
        rows = 0
        for row in reader:
            rows += 1
            if None in row or set(row) != set(RELEASED_COLUMNS):
                raise ValueError(f"malformed row in {path} at data row {rows}")
            empty = [
                column
                for column in REQUIRED_NONEMPTY_COLUMNS
                if not str(row.get(column) or "").strip()
            ]
            if empty:
                raise ValueError(
                    f"empty required columns {sorted(empty)} in {path} at data row {rows}"
                )
            material_id = str(row["material_id"]).strip()
            if material_id in ids:
                raise ValueError(f"duplicate material_id {material_id!r} in {path}")
            ids.add(material_id)
    if rows != int(expected_rows):
        raise ValueError(f"{path} has {rows} rows; expected {expected_rows}")
    return ids


def stage_visible_csvs(
    data_dir: Path,
    csv_dir: Path,
    *,
    expected_rows: Mapping[str, int] = EXPECTED_SPLIT_ROWS,
) -> dict[str, Any]:
    """Validate the canonical visible registry and copy train/val only."""
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"visible-data manifest missing: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if (
        manifest.get("schema") != VISIBLE_SCHEMA
        or manifest.get("canonical_verified") is not True
        or manifest.get("released_columns") != RELEASED_COLUMNS
        or manifest.get("property_columns_released") is not True
    ):
        raise ValueError("L1 received a non-canonical visible-data manifest")

    sources: dict[str, Path] = {}
    ids: dict[str, set[str]] = {}
    hashes: dict[str, str] = {}
    for split in ("train", "val"):
        expected = int(expected_rows[split])
        source = data_dir / split / "structures.csv"
        node = manifest.get("splits", {}).get(split, {}).get("output", {})
        if not source.is_file():
            raise FileNotFoundError(f"canonical {split} CSV missing: {source}")
        digest = sha256_file(source)
        if int(node.get("row_count", -1)) != expected or str(
            node.get("sha256", "")
        ).lower() != digest:
            raise ValueError(f"canonical {split} split does not match its manifest")
        ids[split] = _load_split_ids(source, expected)
        sources[split] = source
        hashes[split] = digest
    overlap = ids["train"].intersection(ids["val"])
    if overlap:
        example = min(overlap)
        raise ValueError(f"train and val material_id sets overlap (for example {example!r})")

    csv_dir.mkdir(parents=True, exist_ok=False)
    for split, source in sources.items():
        shutil.copyfile(source, csv_dir / f"{split}.csv")
    return {
        "visible_manifest_sha256": sha256_file(manifest_path),
        "train_csv_sha256": hashes["train"],
        "val_csv_sha256": hashes["val"],
        "train_rows": int(expected_rows["train"]),
        "val_rows": int(expected_rows["val"]),
        "property_labels_available": True,
        "property_labels_used": False,
        "conditioned_properties": [],
    }


def _bounded_int(value: Any, name: str, lower: int, upper: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if parsed < lower or parsed > upper:
        raise ValueError(f"{name} must be in [{lower}, {upper}]")
    return parsed


def reference_settings(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the exact four-GPU/two-hour CDVAE L1 recipe."""
    supplied = dict(config or {})
    training = supplied.get("training", supplied.get("train", {})) or {}
    generation = supplied.get("generation", {}) or {}
    if not isinstance(training, Mapping) or not isinstance(generation, Mapping):
        raise ValueError("training and generation config sections must be mappings")

    max_epochs = _bounded_int(
        training.get("max_epochs", MAX_EPOCHS), "max_epochs", 1, MAX_EPOCHS
    )
    batch_size_per_device = _bounded_int(
        training.get("batch_size_per_device", BATCH_SIZE_PER_DEVICE),
        "batch_size_per_device",
        1,
        256,
    )
    loader_workers = _bounded_int(
        training.get("loader_workers", 4), "loader_workers", 0, 8
    )
    preprocess_workers = _bounded_int(
        training.get("preprocess_workers", 8), "preprocess_workers", 1, 8
    )
    exact_training = {
        "max_epochs": (max_epochs, MAX_EPOCHS),
        "batch_size_per_device": (batch_size_per_device, BATCH_SIZE_PER_DEVICE),
        "loader_workers": (loader_workers, 4),
        "preprocess_workers": (preprocess_workers, 8),
    }
    for field, (observed, expected) in exact_training.items():
        if observed != expected:
            raise ValueError(
                f"the formal L1 recipe fixes training.{field}={expected}; "
                f"observed {observed}"
            )
    n_step_each = _bounded_int(
        generation.get("n_step_each", 100), "generation.n_step_each", 1, 1000
    )
    step_lr = float(generation.get("step_lr", 1.0e-4))
    min_sigma = float(generation.get("min_sigma", 0.0))
    if n_step_each != 100 or step_lr != 1.0e-4 or min_sigma != 0.0:
        raise ValueError(
            "the L1 paper-anchor Langevin schedule is fixed at "
            "n_step_each=100, step_lr=1e-4, min_sigma=0"
        )
    if not math.isfinite(step_lr) or not math.isfinite(min_sigma):
        raise ValueError("generation Langevin parameters must be finite")

    generation_batch_size = _bounded_int(
        generation.get("batch_size", 1_024),
        "generation.batch_size",
        1,
        1_024,
    )
    if generation_batch_size != 1_024:
        raise ValueError("the formal L1 direct-sampling batch size is fixed at 1024")

    settings = {
        "method": "CDVAE",
        "source_commit": CDVAE_COMMIT,
        "structure_only": True,
        "property_labels_available": True,
        "property_labels_used": False,
        "conditioned_properties": [],
        "property": STRUCTURE_PROPERTY,
        "predict_property": PREDICT_PROPERTY,
        "property_loss_weight": PROPERTY_LOSS_WEIGHT,
        "pretrained_weights": False,
        "external_gemnet_scales": False,
        "gemnet_scale_policy": GEMNET_SCALE_POLICY,
        "gemnet_scale_count": GEMNET_SCALE_COUNT,
        "gemnet_scale_requires_grad": False,
        "gemnet_scale_artifact": GEMNET_SCALE_ARTIFACT,
        "gemnet_scale_json": {},
        "training": {
            "devices": FORMAL_DEVICES,
            "accelerator": "gpu",
            "gpu_contract": GPU_CONTRACT,
            "fit_budget_sec": FIT_BUDGET_SEC,
            "fit_clock_boundary": FIT_CLOCK_BOUNDARY,
            "max_epochs": max_epochs,
            "teacher_forcing_max_epoch": TEACHER_FORCING_MAX_EPOCH,
            "batch_size_per_device": batch_size_per_device,
            "global_batch_size": GLOBAL_BATCH_SIZE,
            "loader_workers": loader_workers,
            "preprocess_workers": preprocess_workers,
            "check_val_every_n_epoch": CHECK_VAL_EVERY_N_EPOCH,
            "precision": "32-true",
            "optimizer": "Adam",
            "learning_rate": 1.0e-3,
            "lr_scheduler_enabled": True,
            "lr_scheduler": "ReduceLROnPlateau",
            "validation_role": "learning_rate_scheduler_only",
            "checkpoint_policy": "wall_clock_cutoff",
            "checkpoint_monitor": "wall_clock_cutoff",
            "external_graph_cache": False,
            "graph_cache_policy": "build_from_staged_csv_inside_outer_budget",
            "total_parameter_count": TOTAL_PARAMETER_COUNT,
            "trainable_parameter_count": TRAINABLE_PARAMETER_COUNT,
            "nontrainable_parameter_count": NONTRAINABLE_PARAMETER_COUNT,
        },
        "generation": {
            "batch_size": generation_batch_size,
            "n_step_each": n_step_each,
            "step_lr": step_lr,
            "min_sigma": min_sigma,
            "save_traj": False,
            "disable_bar": True,
            "sampling_semantics": "one_direct_sample_per_latent_no_selection",
        },
    }
    return settings


# ---------------------------------------------------------------------------
# PL2-compatible CDVAE runtime worker.
# ---------------------------------------------------------------------------


sys.dont_write_bytecode = True


_DEFAULT_WORLD_SIZE = FORMAL_DEVICES
_EXPECTED_VALIDATION_COUNT = 9_047
_CHECKPOINT_MONITOR = "val_loss"
_VALIDATION_AGGREGATION_POLICY = (
    "exact_disjoint_rank_stride_global_sample_weighted_sum_count_all_reduce"
)


def _exact_validation_indices(
    dataset_size: int, world_size: int, rank: int
) -> tuple[int, ...]:
    """Return one non-padded, deterministic rank shard of a validation set."""
    values = (dataset_size, world_size, rank)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise TypeError("dataset_size, world_size, and rank must be integers")
    if dataset_size < 0 or world_size <= 0 or rank < 0 or rank >= world_size:
        raise ValueError("invalid distributed validation shard parameters")
    return tuple(range(rank, dataset_size, world_size))


def _json_constant_rejected(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def _atomic_torch_save(torch: Any, value: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _trusted_torch_load(torch: Any, path: Path) -> Any:
    """Load a cache created in this receipt-bound run across Torch defaults."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # Torch releases before the weights_only keyword.
        return torch.load(path, map_location="cpu")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_external_graph_cache(
    cache_dir: Path, train_csv: Path, val_csv: Path
) -> dict[str, Any]:
    receipt_path = cache_dir / "cache_receipt.json"
    if not receipt_path.is_file():
        raise FileNotFoundError(f"external graph-cache receipt missing: {receipt_path}")
    with receipt_path.open("r", encoding="utf-8") as handle:
        receipt = json.load(handle, parse_constant=_json_constant_rejected)
    if (
        not isinstance(receipt, dict)
        or receipt.get("schema")
        != "task.crystalgen_sun.cdvae_graph_cache.v1"
        or receipt.get("structure_only") is not True
        or receipt.get("property") != STRUCTURE_PROPERTY
        or receipt.get("property_labels_used") is not False
        or receipt.get("cdvae_commit") != CDVAE_COMMIT
        or receipt.get("source_tree_sha256") != CDVAE_TREE_SHA256
        or receipt.get("niggli") is not True
        or receipt.get("primitive") is not False
        or receipt.get("graph_method") != "crystalnn"
        or receipt.get("lattice_scale_method") != "scale_length"
    ):
        raise RuntimeError("external graph-cache receipt violates structure-only schema")
    expected_csv_hashes = {
        "train": _sha256_file(train_csv),
        "val": _sha256_file(val_csv),
    }
    if receipt.get("source_csv_sha256") != expected_csv_hashes:
        raise RuntimeError("external graph cache is bound to different train/val CSV bytes")
    for split, expected_rows in (("train", 27_136), ("val", 9_047)):
        path = cache_dir / f"{split}.pt"
        node = receipt.get("splits", {}).get(split, {})
        if (
            not path.is_file()
            or node.get("rows") != expected_rows
            or node.get("cache") != path.name
            or node.get("cache_sha256") != _sha256_file(path)
        ):
            raise RuntimeError(f"external {split} graph cache violates its receipt")
    return receipt


def _write_empty_json(path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump({}, handle, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, path)


def _require_empty_json(path: Path) -> None:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle, parse_constant=_json_constant_rejected)
    if payload != {}:
        raise RuntimeError(f"GemNet scale artifact must remain an empty JSON object: {path}")


def _require_unit_gemnet_scales(model: Any, torch: Any) -> int:
    scale_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if name.endswith("scale_factor")
    ]
    if len(scale_parameters) != GEMNET_SCALE_COUNT:
        raise RuntimeError(
            f"expected {GEMNET_SCALE_COUNT} GemNet scale parameters; "
            f"observed {len(scale_parameters)}"
        )
    if any(bool(parameter.requires_grad) for parameter in scale_parameters):
        raise RuntimeError("GemNet scale parameters must remain non-trainable")
    scales = [parameter.detach() for parameter in scale_parameters]
    if any(not torch.equal(value, torch.ones_like(value)) for value in scales):
        raise RuntimeError("GemNet scale parameters must remain fresh, unfitted unit values")
    return len(scales)


def _require_full_model_parameter_counts(model: Any) -> tuple[int, int, int]:
    total = sum(int(parameter.numel()) for parameter in model.parameters())
    trainable = sum(
        int(parameter.numel())
        for parameter in model.parameters()
        if bool(parameter.requires_grad)
    )
    nontrainable = total - trainable
    observed = (total, trainable, nontrainable)
    expected = (
        TOTAL_PARAMETER_COUNT,
        TRAINABLE_PARAMETER_COUNT,
        NONTRAINABLE_PARAMETER_COUNT,
    )
    if observed != expected:
        raise RuntimeError(
            "CDVAE model parameter counts violate the full upstream architecture: "
            f"expected {expected}, observed {observed}"
        )
    return observed


def _install_pyg_swish_compat(torch: Any) -> bool:
    """Restore PyG 1.x's removed ``nn.acts.swish`` import for pinned CDVAE."""
    try:
        import torch_geometric.nn.acts as acts
    except ModuleNotFoundError as exc:
        if exc.name != "torch_geometric.nn.acts":
            raise
        acts = types.ModuleType("torch_geometric.nn.acts")
        acts.__package__ = "torch_geometric.nn"
        sys.modules["torch_geometric.nn.acts"] = acts
    if hasattr(acts, "swish"):
        return False

    def swish(value: Any) -> Any:
        return value * torch.sigmoid(value)

    swish.__name__ = "swish"
    swish.__module__ = "torch_geometric.nn.acts"
    acts.swish = swish
    return True


def _run(args: argparse.Namespace) -> None:
    started = time.monotonic()
    runtime_budget_sec = int(args.wall_seconds)
    if runtime_budget_sec <= 0 or runtime_budget_sec > MAX_RETRAIN_BUDGET_SEC:
        raise RuntimeError("CDVAE runtime wall must be in (0, 14400] seconds")
    expected_world_size = int(args.devices)
    if expected_world_size <= 0 or expected_world_size > 8:
        raise RuntimeError("CDVAE runtime devices must be in [1, 8]")
    checkpoint_policy = str(args.checkpoint_policy)
    if checkpoint_policy != "wall_clock_cutoff":
        raise RuntimeError(f"unsupported checkpoint policy: {checkpoint_policy!r}")
    root = Path(args.cdvae_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    train_csv = Path(args.train_csv).resolve()
    val_csv = Path(args.val_csv).resolve()
    cache_dir = (
        Path(args.graph_cache_dir).expanduser().resolve()
        if args.graph_cache_dir
        else out_dir / "graph_cache"
    )
    run_dir = out_dir / "lightning"
    process_local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if args.graph_cache_dir:
        if not cache_dir.is_dir():
            raise FileNotFoundError(f"external graph-cache directory missing: {cache_dir}")
    else:
        cache_dir.mkdir(parents=True, exist_ok=process_local_rank != 0)
    run_dir.mkdir(parents=True, exist_ok=process_local_rank != 0)
    external_cache_receipt = (
        _validate_external_graph_cache(cache_dir, train_csv, val_csv)
        if args.graph_cache_dir
        else None
    )

    os.environ["PROJECT_ROOT"] = str(root)
    solution_dir = str(Path(__file__).resolve().parent)
    if solution_dir not in sys.path:
        sys.path.insert(0, solution_dir)
    if str(root) not in sys.path:
        sys.path.insert(1, str(root))

    import hydra
    import pytorch_lightning as pl
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf, open_dict
    from torch.utils.data import Dataset, Sampler
    from torch.utils.data.distributed import DistributedSampler
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader

    from cdvae.common.data_utils import get_scaler_from_data_list
    from cdvae.pl_data.datamodule import worker_init_fn
    from cdvae.pl_data.dataset import CrystDataset

    # The signed owner environment enabled TensorFloat-32 matmuls. Make that
    # numerical and throughput policy explicit so a clean container reproduces
    # the same two-hour CDVAE training trajectory.
    torch.set_float32_matmul_precision("high")
    if (
        torch.get_float32_matmul_precision() != "high"
        or not torch.backends.cuda.matmul.allow_tf32
    ):
        raise RuntimeError("signed CDVAE Tensor Core policy is not active")

    pyg_swish_compat_installed = _install_pyg_swish_compat(torch)

    with Path(args.settings).open("r", encoding="utf-8") as handle:
        settings = json.load(handle, parse_constant=_json_constant_rejected)
    training = settings["training"]
    if (
        settings.get("external_gemnet_scales") is not False
        or settings.get("gemnet_scale_policy") != GEMNET_SCALE_POLICY
        or settings.get("gemnet_scale_count") != GEMNET_SCALE_COUNT
        or settings.get("gemnet_scale_requires_grad") is not False
        or settings.get("gemnet_scale_artifact") != GEMNET_SCALE_ARTIFACT
        or settings.get("gemnet_scale_json") != {}
    ):
        raise RuntimeError("reference settings violate the fresh GemNet scale contract")
    exact_training = {
        "devices": FORMAL_DEVICES,
        "gpu_contract": GPU_CONTRACT,
        "fit_budget_sec": FIT_BUDGET_SEC,
        "fit_clock_boundary": FIT_CLOCK_BOUNDARY,
        "max_epochs": MAX_EPOCHS,
        "teacher_forcing_max_epoch": TEACHER_FORCING_MAX_EPOCH,
        "batch_size_per_device": BATCH_SIZE_PER_DEVICE,
        "global_batch_size": GLOBAL_BATCH_SIZE,
        "check_val_every_n_epoch": CHECK_VAL_EVERY_N_EPOCH,
        "optimizer": "Adam",
        "learning_rate": 1.0e-3,
        "lr_scheduler_enabled": True,
        "lr_scheduler": "ReduceLROnPlateau",
        "validation_role": "learning_rate_scheduler_only",
        "checkpoint_policy": "wall_clock_cutoff",
        "checkpoint_monitor": "wall_clock_cutoff",
        "external_graph_cache": False,
        "graph_cache_policy": "build_from_staged_csv_inside_outer_budget",
        "total_parameter_count": TOTAL_PARAMETER_COUNT,
        "trainable_parameter_count": TRAINABLE_PARAMETER_COUNT,
        "nontrainable_parameter_count": NONTRAINABLE_PARAMETER_COUNT,
    }
    for field, expected in exact_training.items():
        if training.get(field) != expected:
            raise RuntimeError(
                f"reference settings violate formal training.{field}: "
                f"expected {expected!r}, observed {training.get(field)!r}"
            )
    if expected_world_size != FORMAL_DEVICES or checkpoint_policy != "wall_clock_cutoff":
        raise RuntimeError("formal CDVAE runtime requires four-GPU wall-clock cutoff mode")
    if args.fit_seconds is not None and not 0 < int(args.fit_seconds) <= FIT_BUDGET_SEC:
        raise RuntimeError(
            f"formal CDVAE fit cutoff must not exceed {FIT_BUDGET_SEC} seconds"
        )
    if args.graph_cache_dir:
        raise RuntimeError(
            "formal CDVAE reproduction must build its graph cache inside the outer wall"
        )

    if (
        not torch.cuda.is_available()
        or torch.cuda.device_count() != expected_world_size
    ):
        raise RuntimeError(
            "CDVAE runtime requires exactly "
            f"{expected_world_size} visible CUDA devices"
        )
    gpu_names = [
        torch.cuda.get_device_name(index) for index in range(expected_world_size)
    ]
    if any(not isinstance(name, str) or not name.strip() for name in gpu_names):
        raise RuntimeError("formal CDVAE runtime observed an unnamed CUDA device")

    scale_path = out_dir / GEMNET_SCALE_ARTIFACT
    if process_local_rank == 0:
        if scale_path.exists():
            raise RuntimeError(f"fresh GemNet scale artifact already exists: {scale_path}")
        _write_empty_json(scale_path)
    scale_deadline = started + int(args.wall_seconds) - 60
    while not scale_path.is_file():
        if time.monotonic() >= scale_deadline:
            raise RuntimeError("timed out waiting for rank-zero GemNet scale artifact")
        time.sleep(0.1)
    _require_empty_json(scale_path)

    with initialize_config_dir(version_base="1.1", config_dir=str(root / "conf")):
        cfg = compose(config_name="default", overrides=["data=mp_20", "model=vae"])
    with open_dict(cfg):
        cfg.data.root_path = str(train_csv.parent)
        cfg.data.prop = STRUCTURE_PROPERTY
        cfg.data.num_targets = 6
        cfg.data.preprocess_workers = int(training["preprocess_workers"])
        cfg.data.train_max_epochs = int(training["max_epochs"])
        cfg.data.teacher_forcing_max_epoch = int(training["teacher_forcing_max_epoch"])
        cfg.model.predict_property = PREDICT_PROPERTY
        cfg.model.cost_property = PROPERTY_LOSS_WEIGHT
        cfg.model.decoder.scale_file = str(scale_path)
        cfg.train.random_seed = int(args.seed)
        cfg.train.deterministic = True
        # Keep the upstream ReduceLROnPlateau schedule.  Validation is part of
        # CDVAE's optimization recipe (not just checkpoint selection): removing
        # it leaves Adam at 1e-3 and can make the latent/composition path diverge.
    assert cfg.data.prop == "scaled_lattice"
    assert cfg.model.predict_property is False
    assert float(cfg.model.cost_property) == 0.0
    assert Path(str(cfg.model.decoder.scale_file)).resolve() == scale_path
    if int(cfg.logging.val_check_interval) != CHECK_VAL_EVERY_N_EPOCH:
        raise RuntimeError("pinned CDVAE validation interval is no longer five epochs")

    class CachedStructureDataset(Dataset):
        """Upstream CrystDataset semantics over an owner-created graph cache."""

        def __init__(self, cached_data: list[dict[str, Any]], source: Path):
            super().__init__()
            self.cached_data = cached_data
            self.path = str(source)
            self.name = f"structure-only {source.stem}"
            self.prop = STRUCTURE_PROPERTY
            self.lattice_scaler = None
            self.scaler = None

        def __len__(self) -> int:
            return len(self.cached_data)

        def __getitem__(self, index: int):
            item = self.cached_data[index]
            prop = self.scaler.transform(item[self.prop])
            (
                frac_coords,
                atom_types,
                lengths,
                angles,
                edge_indices,
                to_jimages,
                num_atoms,
            ) = item["graph_arrays"]
            return Data(
                frac_coords=torch.as_tensor(frac_coords, dtype=torch.float32),
                atom_types=torch.as_tensor(atom_types, dtype=torch.long),
                lengths=torch.as_tensor(lengths, dtype=torch.float32).view(1, -1),
                angles=torch.as_tensor(angles, dtype=torch.float32).view(1, -1),
                edge_index=torch.as_tensor(edge_indices.T, dtype=torch.long).contiguous(),
                to_jimages=torch.as_tensor(to_jimages, dtype=torch.long),
                num_atoms=int(num_atoms),
                num_bonds=int(edge_indices.shape[0]),
                num_nodes=int(num_atoms),
                y=prop.view(1, -1),
            )

    def build_or_load(split: str, csv_path: Path) -> CachedStructureDataset:
        cache_path = cache_dir / f"{split}.pt"
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        created_data = None
        if not cache_path.is_file() and local_rank == 0:
            upstream = CrystDataset(
                name=f"structure-only {split}",
                path=str(csv_path),
                prop=STRUCTURE_PROPERTY,
                niggli=bool(cfg.data.niggli),
                primitive=bool(cfg.data.primitive),
                graph_method=str(cfg.data.graph_method),
                preprocess_workers=int(cfg.data.preprocess_workers),
                lattice_scale_method=str(cfg.data.lattice_scale_method),
            )
            created_data = upstream.cached_data
            _atomic_torch_save(torch, created_data, cache_path)
        deadline = started + int(args.wall_seconds) - 60
        while not cache_path.is_file():
            if time.monotonic() >= deadline:
                raise RuntimeError(f"timed out waiting for rank-zero {split} graph cache")
            time.sleep(0.5)
        cached_data = (
            created_data
            if created_data is not None
            else _trusted_torch_load(torch, cache_path)
        )
        return CachedStructureDataset(cached_data, csv_path)

    def distributed_identity() -> tuple[int, int]:
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            raise RuntimeError("DDP process group was not initialized before data loading")
        world_size = int(torch.distributed.get_world_size())
        rank = int(torch.distributed.get_rank())
        if world_size != expected_world_size or rank < 0 or rank >= world_size:
            raise RuntimeError(
                "formal CDVAE validation requires "
                f"world_size={expected_world_size}; "
                f"observed world_size={world_size}, rank={rank}"
            )
        return world_size, rank

    class ExactValidationSampler(Sampler[int]):
        """No padding, repetition, dropping, or shuffling across DDP ranks."""

        def __init__(self, dataset: Dataset, world_size: int, rank: int):
            self.indices = _exact_validation_indices(len(dataset), world_size, rank)

        def __iter__(self):
            return iter(self.indices)

        def __len__(self) -> int:
            return len(self.indices)

    class StructureOnlyDataModule(pl.LightningDataModule):
        def __init__(self):
            super().__init__()
            self.train_dataset = None
            self.val_dataset = None
            self.lattice_scaler = None
            self.scaler = None

        def prepare_data(self) -> None:
            return None

        def setup(self, stage: str | None = None) -> None:
            if stage not in (None, "fit") or self.train_dataset is not None:
                return
            self.train_dataset = build_or_load("train", train_csv)
            self.val_dataset = build_or_load("val", val_csv)
            # Both are fit from train.cached_data only. Validation receives copies
            # and contributes no gradients, examples, priors, or fitted statistics.
            self.lattice_scaler = get_scaler_from_data_list(
                self.train_dataset.cached_data, key=STRUCTURE_PROPERTY
            )
            self.scaler = self.lattice_scaler.copy()
            self.train_dataset.lattice_scaler = self.lattice_scaler
            self.train_dataset.scaler = self.scaler
            if self.val_dataset is not None:
                self.val_dataset.lattice_scaler = self.lattice_scaler
                self.val_dataset.scaler = self.scaler

        def train_dataloader(self):
            world_size, rank = distributed_identity()
            loader_workers = int(training["loader_workers"])
            return DataLoader(
                self.train_dataset,
                sampler=DistributedSampler(
                    self.train_dataset,
                    num_replicas=world_size,
                    rank=rank,
                    shuffle=True,
                    seed=int(args.seed),
                    drop_last=False,
                ),
                shuffle=False,
                batch_size=int(training["batch_size_per_device"]),
                num_workers=loader_workers,
                worker_init_fn=worker_init_fn,
                pin_memory=True,
                persistent_workers=loader_workers > 0,
                **({"prefetch_factor": 4} if loader_workers > 0 else {}),
            )

        def val_dataloader(self):
            if self.val_dataset is None:
                return None
            world_size, rank = distributed_identity()
            if len(self.val_dataset) != _EXPECTED_VALIDATION_COUNT:
                raise RuntimeError(
                    f"validation cache has {len(self.val_dataset)} structures; "
                    f"expected {_EXPECTED_VALIDATION_COUNT}"
                )
            sampler = ExactValidationSampler(self.val_dataset, world_size, rank)
            local_sizes = [
                len(_exact_validation_indices(len(self.val_dataset), world_size, item))
                for item in range(world_size)
            ]
            batch_size = int(training["batch_size_per_device"])
            batch_counts = [math.ceil(size / batch_size) for size in local_sizes]
            if len(set(batch_counts)) != 1:
                raise RuntimeError(
                    "configured validation batch size would give unequal DDP forward "
                    f"counts without padding: local_sizes={local_sizes}, "
                    f"batch_counts={batch_counts}"
                )
            model._task_expected_local_validation_count = len(sampler)
            loader_workers = int(training["loader_workers"])
            return DataLoader(
                self.val_dataset,
                shuffle=False,
                sampler=sampler,
                batch_size=batch_size,
                num_workers=loader_workers,
                worker_init_fn=worker_init_fn,
                pin_memory=True,
                persistent_workers=loader_workers > 0,
                **({"prefetch_factor": 4} if loader_workers > 0 else {}),
            )

    pl.seed_everything(int(args.seed), workers=True)
    datamodule = StructureOnlyDataModule()
    datamodule.setup("fit")
    model = hydra.utils.instantiate(
        cfg.model,
        optim=cfg.optim,
        data=cfg.data,
        logging=cfg.logging,
        _recursive_=False,
    )
    upstream_configure_optimizers = model.configure_optimizers.__func__

    def configure_optimizers_pl2_compat(self: Any) -> dict[str, Any]:
        """Keep the upstream scheduler while allowing its first val at epoch 5."""
        configured = upstream_configure_optimizers(self)
        if not isinstance(configured, dict) or "monitor" not in configured:
            raise RuntimeError("upstream CDVAE optimizer omitted val_loss scheduler")
        return {
            "optimizer": configured["optimizer"],
            "lr_scheduler": {
                "scheduler": configured["lr_scheduler"],
                "monitor": configured["monitor"],
                "interval": "epoch",
                "frequency": 1,
                # Lightning 2 otherwise errors in epochs 1-4, before the
                # upstream val_check_interval=5 emits its first val_loss.
                "strict": False,
            },
        }

    model.configure_optimizers = MethodType(configure_optimizers_pl2_compat, model)
    model.lattice_scaler = datamodule.lattice_scaler.copy()
    model.scaler = datamodule.scaler.copy()
    _require_empty_json(scale_path)
    _require_unit_gemnet_scales(model, torch)
    total_parameter_count, trainable_parameter_count, nontrainable_parameter_count = (
        _require_full_model_parameter_counts(model)
    )

    def exact_validation_epoch_start(self: Any) -> None:
        self._task_validation_loss_sum = torch.zeros(
            (), dtype=torch.float64, device=self.device
        )
        self._task_validation_sample_count = torch.zeros(
            (), dtype=torch.int64, device=self.device
        )

    def exact_validation_step(self: Any, batch: Any, batch_idx: int) -> Any:
        outputs = self(batch, teacher_forcing=False, training=False)
        _metrics, loss = self.compute_stats(batch, outputs, prefix="val")
        batch_count = int(batch.num_graphs)
        if batch_count <= 0 or not bool(torch.isfinite(loss.detach()).all()):
            raise RuntimeError("validation produced an empty or non-finite batch loss")
        self._task_validation_loss_sum.add_(
            loss.detach().to(dtype=torch.float64) * batch_count
        )
        self._task_validation_sample_count.add_(batch_count)
        return loss.detach()

    def exact_validation_epoch_end(self: Any) -> None:
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            raise RuntimeError("validation aggregation requires an initialized DDP group")
        world_size = int(torch.distributed.get_world_size())
        if world_size != expected_world_size:
            raise RuntimeError(
                "validation aggregation requires "
                f"world_size={expected_world_size}; observed {world_size}"
            )
        local_count = int(self._task_validation_sample_count.detach().cpu())
        expected_local_count = int(
            getattr(self, "_task_expected_local_validation_count", -1)
        )
        if local_count != expected_local_count:
            raise RuntimeError(
                f"rank validation count mismatch: expected {expected_local_count}, "
                f"observed {local_count}"
            )
        reduced = torch.stack(
            (
                self._task_validation_loss_sum,
                self._task_validation_sample_count.to(dtype=torch.float64),
            )
        )
        torch.distributed.all_reduce(reduced, op=torch.distributed.ReduceOp.SUM)
        global_count = int(reduced[1].detach().cpu())
        if global_count != _EXPECTED_VALIDATION_COUNT:
            raise RuntimeError(
                f"global validation saw {global_count} structures; "
                f"expected {_EXPECTED_VALIDATION_COUNT}"
            )
        global_loss = reduced[0] / reduced[1]
        if not bool(torch.isfinite(global_loss)) or not bool(global_loss > 0):
            raise RuntimeError("global sample-weighted validation loss is not finite-positive")
        self._task_last_global_validation_count = global_count
        self._task_last_global_validation_loss = float(global_loss.detach().cpu())
        # This is the only val_loss logged by the adapted validation path.  Every
        # rank logs the already-all-reduced scalar, so the LR scheduler observes
        # the same exact 9,047-sample value.
        self.log(
            _CHECKPOINT_MONITOR,
            global_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=False,
            sync_dist=False,
            batch_size=global_count,
        )

    model.on_validation_epoch_start = MethodType(exact_validation_epoch_start, model)
    model.validation_step = MethodType(exact_validation_step, model)
    model.on_validation_epoch_end = MethodType(exact_validation_epoch_end, model)

    elapsed_before_fit = time.monotonic() - started
    finalize_reserve = 180
    if args.fit_seconds is None:
        # Recipe-or-wall: the fit window is whatever the runtime wall leaves
        # after preprocessing and the finalization reserve, capped at the
        # owner recipe's 7,200 s pure-fit cutoff.
        fit_seconds = min(
            int(args.wall_seconds - elapsed_before_fit - finalize_reserve),
            FIT_BUDGET_SEC,
        )
    else:
        fit_seconds = int(args.fit_seconds)
        if fit_seconds <= 0:
            raise RuntimeError("CDVAE fit wall must be positive")
        if elapsed_before_fit + fit_seconds + finalize_reserve > args.wall_seconds:
            raise RuntimeError(
                "runtime wall cannot contain preprocessing, requested fit wall, "
                "and finalization reserve"
            )
    if fit_seconds < 60:
        raise RuntimeError("CDVAE graph preprocessing left less than 60 seconds for fitting")
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    cutoff_checkpoint_path = checkpoint_dir / "wall-clock-cutoff.ckpt"

    class EpochProgress(pl.Callback):
        """Emit one durable log line per epoch instead of a per-step TQDM bar."""

        def __init__(self) -> None:
            super().__init__()
            self.fit_started = None

        def on_fit_start(self, _trainer: Any, _pl_module: Any) -> None:
            self.fit_started = time.monotonic()

        def on_train_epoch_end(self, trainer: Any, _pl_module: Any) -> None:
            if trainer.is_global_zero and self.fit_started is not None:
                train_loss_value = trainer.callback_metrics.get("train_loss_epoch")
                train_loss = (
                    float(train_loss_value.detach().cpu())
                    if train_loss_value is not None
                    else float("nan")
                )
                learning_rate = float(trainer.optimizers[0].param_groups[0]["lr"])
                last_val_loss = float(
                    getattr(_pl_module, "_task_last_global_validation_loss", float("nan"))
                )
                print(
                    "[cdvae-progress] "
                    f"epoch={int(trainer.current_epoch)} "
                    f"global_step={int(trainer.global_step)} "
                    f"fit_elapsed_sec={time.monotonic() - self.fit_started:.1f} "
                    f"train_loss={train_loss:.6f} "
                    f"lr={learning_rate:.8g} "
                    f"last_val_loss={last_val_loss:.6f}",
                    flush=True,
                )

    class WallClockCutoff(pl.Callback):
        """Save the first complete optimizer step at the fixed wall cutoff."""

        def __init__(self) -> None:
            super().__init__()
            self.saved = False
            self.saved_elapsed_sec = None
            self.saved_fit_elapsed_sec = None
            self.trigger_fit_elapsed_sec = None
            self.fit_started_monotonic = None
            self.fit_started_utc = None
            self.fit_deadline_monotonic = None

        def on_fit_start(self, trainer: Any, pl_module: Any) -> None:
            if (
                not torch.distributed.is_available()
                or not torch.distributed.is_initialized()
            ):
                raise RuntimeError("wall-clock cutoff requires initialized DDP")
            payload = [None, None]
            if int(torch.distributed.get_rank()) == 0:
                payload = [
                    float(time.monotonic()),
                    datetime.now(timezone.utc).isoformat(),
                ]
            torch.distributed.broadcast_object_list(payload, src=0)
            self.fit_started_monotonic = float(payload[0])
            self.fit_started_utc = str(payload[1])
            self.fit_deadline_monotonic = self.fit_started_monotonic + fit_seconds
            trainer.strategy.barrier("task_cdvae_fit_clock_started")

        def _save_and_stop(self, trainer: Any) -> None:
            if self.saved:
                return
            if self.fit_started_monotonic is None:
                raise RuntimeError("fit clock was not initialized")
            self.trigger_fit_elapsed_sec = time.monotonic() - self.fit_started_monotonic
            trainer.save_checkpoint(str(cutoff_checkpoint_path))
            trainer.strategy.barrier("task_cdvae_cutoff_checkpoint_saved")
            self.saved = True
            self.saved_elapsed_sec = time.monotonic() - started
            self.saved_fit_elapsed_sec = time.monotonic() - self.fit_started_monotonic
            trainer.should_stop = True

        def on_train_batch_end(
            self,
            trainer: Any,
            _pl_module: Any,
            _outputs: Any,
            _batch: Any,
            _batch_idx: int,
        ) -> None:
            if self.fit_deadline_monotonic is None:
                raise RuntimeError("fit deadline was not initialized")
            cutoff_vote = torch.tensor(
                [int(time.monotonic() >= self.fit_deadline_monotonic)],
                dtype=torch.int32,
                device=_pl_module.device,
            )
            torch.distributed.all_reduce(cutoff_vote, op=torch.distributed.ReduceOp.MAX)
            if int(cutoff_vote.item()) != 0:
                self._save_and_stop(trainer)

        def on_train_end(self, trainer: Any, _pl_module: Any) -> None:
            if self.saved:
                return
            if (
                self.fit_deadline_monotonic is None
                or time.monotonic() < self.fit_deadline_monotonic
            ):
                raise RuntimeError("max_epochs ended before the wall-clock cutoff")
            self._save_and_stop(trainer)

    cutoff_callback = WallClockCutoff()
    runtime_callbacks = [cutoff_callback, EpochProgress()]
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=expected_world_size,
        strategy="ddp_find_unused_parameters_true",
        precision="32-true",
        max_epochs=int(training["max_epochs"]),
        default_root_dir=run_dir,
        logger=False,
        callbacks=runtime_callbacks,
        deterministic="warn",
        check_val_every_n_epoch=int(cfg.logging.val_check_interval),
        limit_val_batches=1.0,
        num_sanity_val_steps=0,
        gradient_clip_val=0.5,
        gradient_clip_algorithm="value",
        enable_checkpointing=False,
        enable_progress_bar=False,
        log_every_n_steps=20,
        use_distributed_sampler=False,
    )
    # No ckpt_path is supplied: this is a fresh random-initialized fit.
    trainer.fit(model=model, datamodule=datamodule)

    if trainer.is_global_zero:
        _require_empty_json(scale_path)
        scale_count = _require_unit_gemnet_scales(model, torch)
        selected_path = cutoff_checkpoint_path
        if not selected_path.is_file() or not cutoff_callback.saved:
            raise RuntimeError("training ended before the wall-clock checkpoint existed")
        try:
            selected_checkpoint = torch.load(
                selected_path, map_location="cpu", weights_only=False
            )
        except TypeError:
            selected_checkpoint = torch.load(selected_path, map_location="cpu")
        if not isinstance(selected_checkpoint, dict):
            raise RuntimeError("selected checkpoint metadata is not a mapping")
        selected_epoch = selected_checkpoint.get("epoch")
        selected_global_step = selected_checkpoint.get("global_step")
        if (
            isinstance(selected_epoch, bool)
            or not isinstance(selected_epoch, int)
            or selected_epoch < 0
            or isinstance(selected_global_step, bool)
            or not isinstance(selected_global_step, int)
            or selected_global_step <= 0
        ):
            raise RuntimeError("selected checkpoint epoch/global_step is invalid")
        validation_count = int(
            getattr(model, "_task_last_global_validation_count", -1)
        )
        last_validation_loss = float(
            getattr(model, "_task_last_global_validation_loss", float("nan"))
        )
        if validation_count != _EXPECTED_VALIDATION_COUNT:
            raise RuntimeError("completed fit did not retain the exact validation count")
        if not math.isfinite(last_validation_loss) or last_validation_loss <= 0.0:
            raise RuntimeError(
                "completed fit did not retain a finite-positive validation loss"
            )
        validation_role = "learning_rate_scheduler_only"
        validation_aggregation = _VALIDATION_AGGREGATION_POLICY
        checkpoint_monitor = "wall_clock_cutoff"
        shutil.copyfile(selected_path, out_dir / "checkpoint.ckpt")
        torch.save(datamodule.lattice_scaler, out_dir / "lattice_scaler.pt")
        torch.save(datamodule.scaler, out_dir / "prop_scaler.pt")

        # Export only inference-relevant, resolved config; dataset paths/caches are
        # intentionally not needed once the fresh checkpoint is packaged.
        export_model = OmegaConf.to_container(cfg.model, resolve=True)
        if Path(str(export_model["decoder"]["scale_file"])).resolve() != scale_path:
            raise RuntimeError("resolved training config lost the owner GemNet scale lock")
        export_model["decoder"]["scale_file"] = GEMNET_SCALE_PLACEHOLDER
        export_cfg = OmegaConf.create(
            {
                "model": export_model,
                "optim": OmegaConf.to_container(cfg.optim, resolve=True),
                "data": {
                    "max_atoms": int(cfg.data.max_atoms),
                    "lattice_scale_method": str(cfg.data.lattice_scale_method),
                    "teacher_forcing_max_epoch": int(cfg.data.teacher_forcing_max_epoch),
                    "prop": STRUCTURE_PROPERTY,
                },
                "logging": {},
            }
        )
        OmegaConf.save(export_cfg, out_dir / "hparams.yaml", resolve=True)
        elapsed_sec = time.monotonic() - started
        if (
            not math.isfinite(elapsed_sec)
            or elapsed_sec <= 0.0
            or elapsed_sec > runtime_budget_sec
        ):
            raise RuntimeError("CDVAE runtime exceeded its finite-positive wall budget")
        result = {
            "schema": RUNTIME_RESULT_SCHEMA,
            "cdvae_commit": CDVAE_COMMIT,
            "random_initialization": True,
            "pretrained_weights_used": False,
            "structure_only": True,
            "property_labels_available": True,
            "property_labels_used": False,
            "conditioned_properties": [],
            "property": STRUCTURE_PROPERTY,
            "predict_property": PREDICT_PROPERTY,
            "property_loss_weight": PROPERTY_LOSS_WEIGHT,
            "gradient_split": "train_only",
            "statistics_fit_split": "train_only",
            "validation_role": validation_role,
            "external_gemnet_scales_used": False,
            "gemnet_scale_policy": GEMNET_SCALE_POLICY,
            "gemnet_scale_count": scale_count,
            "gemnet_scale_requires_grad": False,
            "gemnet_scale_artifact": GEMNET_SCALE_ARTIFACT,
            "gemnet_scale_json": {},
            "devices": expected_world_size,
            "world_size": expected_world_size,
            "gpu_contract": GPU_CONTRACT,
            "batch_size_per_device": int(training["batch_size_per_device"]),
            "global_batch_size": (
                expected_world_size * int(training["batch_size_per_device"])
            ),
            "max_epochs": int(training["max_epochs"]),
            "teacher_forcing_max_epoch": int(training["teacher_forcing_max_epoch"]),
            "check_val_every_n_epoch": int(cfg.logging.val_check_interval),
            "optimizer": "Adam",
            "learning_rate": float(cfg.optim.optimizer.lr),
            "final_learning_rate": float(trainer.optimizers[0].param_groups[0]["lr"]),
            "lr_scheduler_enabled": bool(cfg.optim.use_lr_scheduler),
            "lr_scheduler": "ReduceLROnPlateau",
            "lr_scheduler_strict": False,
            "total_parameter_count": total_parameter_count,
            "trainable_parameter_count": trainable_parameter_count,
            "nontrainable_parameter_count": nontrainable_parameter_count,
            "deterministic_policy": "warn",
            "observed_gpu_names": gpu_names,
            "budget_sec": runtime_budget_sec,
            "fit_budget_sec": fit_seconds,
            "wall_curtailed": bool(fit_seconds < FIT_BUDGET_SEC),
            "fit_clock_boundary": FIT_CLOCK_BOUNDARY,
            "preprocess_elapsed_sec": round(elapsed_before_fit, 3),
            "fit_started_utc": cutoff_callback.fit_started_utc,
            "fit_started_elapsed_sec": round(
                float(cutoff_callback.fit_started_monotonic - started), 3
            ),
            "fit_elapsed_sec_at_cutoff": round(
                float(cutoff_callback.trigger_fit_elapsed_sec), 3
            ),
            "checkpoint_saved_elapsed_sec": round(
                float(cutoff_callback.saved_elapsed_sec), 3
            ),
            "checkpoint_saved_fit_elapsed_sec": round(
                float(cutoff_callback.saved_fit_elapsed_sec), 3
            ),
            "validation_count": validation_count,
            "validation_aggregation_policy": validation_aggregation,
            "last_validation_loss": last_validation_loss,
            "checkpoint_policy": checkpoint_policy,
            "checkpoint_monitor": checkpoint_monitor,
            "terminal_epoch": selected_epoch,
            "terminal_global_step": selected_global_step,
            "elapsed_sec": round(elapsed_sec, 3),
            "total_elapsed_sec": round(elapsed_sec, 3),
            "external_graph_cache_used": external_cache_receipt is not None,
            "graph_cache_policy": "build_from_staged_csv_inside_outer_budget",
            "pyg_swish_compat_installed": pyg_swish_compat_installed,
            "external_graph_cache_receipt_sha256": (
                _sha256_file(cache_dir / "cache_receipt.json")
                if external_cache_receipt is not None
                else None
            ),
        }
        with (out_dir / "runtime_result.json").open("w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cdvae-root", required=True)
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--val-csv", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--settings", required=True)
    parser.add_argument("--graph-cache-dir")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--wall-seconds", required=True, type=int)
    parser.add_argument("--fit-seconds", type=int)
    parser.add_argument("--devices", type=int, default=_DEFAULT_WORLD_SIZE)
    parser.add_argument(
        "--checkpoint-policy",
        choices=("wall_clock_cutoff",),
        default="wall_clock_cutoff",
    )
    parser.add_argument(
        "--allow-any-gpu",
        action="store_true",
        help="deprecated compatibility flag; the formal recipe permits any CUDA model",
    )
    return parser


if __name__ == "__main__":
    _run(_parser().parse_args())
