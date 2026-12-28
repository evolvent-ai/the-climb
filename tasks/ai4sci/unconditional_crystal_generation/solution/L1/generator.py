"""Direct-sampling adapter for the freshly trained owner-side CDVAE L1 rung.

Every requested slot receives exactly one latent and one upstream Langevin
sample.  There is no oversampling, validity filtering, relaxation, scoring,
reranking, or replacement.  If a raw CDVAE slot cannot be represented as a
pymatgen Structure, ``None`` preserves that failed slot and the fixed interface
serializes it as an invalid raw output.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Iterable, Mapping

from interface import Generator as _GeneratorABC

from cdvae_runtime import (
    BATCH_SIZE_PER_DEVICE,
    CDVAE_COMMIT,
    CDVAE_TREE_SHA256,
    CHECK_VAL_EVERY_N_EPOCH,
    FIT_BUDGET_SEC,
    FIT_CLOCK_BOUNDARY,
    FORMAL_DEVICES,
    GEMNET_SCALE_ARTIFACT,
    GEMNET_SCALE_COUNT,
    GEMNET_SCALE_PLACEHOLDER,
    GEMNET_SCALE_POLICY,
    GLOBAL_BATCH_SIZE,
    GPU_CONTRACT,
    MAX_EPOCHS,
    NONTRAINABLE_PARAMETER_COUNT,
    RUNTIME_RESULT_SCHEMA,
    TEACHER_FORCING_MAX_EPOCH,
    TOTAL_PARAMETER_COUNT,
    TRAINING_RECEIPT_SCHEMA,
    TRAINABLE_PARAMETER_COUNT,
    sha256_file,
    verify_cdvae_root,
)


sys.dont_write_bytecode = True
_REQUIRED_HASHED_ARTIFACTS = (
    "checkpoint.ckpt",
    "hparams.yaml",
    "lattice_scaler.pt",
    "prop_scaler.pt",
    GEMNET_SCALE_ARTIFACT,
    "runtime_result.json",
    "reference_config.json",
    "training.log",
)
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
_MAX_TRAINING_BUDGET_SEC = 14_400
_WORLD_SIZE = FORMAL_DEVICES
_EXPECTED_VALIDATION_COUNT = 9_047
_VALIDATION_AGGREGATION_POLICY = (
    "exact_disjoint_rank_stride_global_sample_weighted_sum_count_all_reduce"
)


def _json_constant_rejected(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def _finite_positive_number(value: Any, field: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise RuntimeError(f"L1 manifest has invalid finite-positive {field}")
    return float(value)


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise RuntimeError(f"L1 manifest has invalid positive {field}")
    return value


def _load_training_manifest(model_dir: Path) -> dict[str, Any]:
    manifest_path = model_dir / "l1_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"fresh L1 training manifest missing: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle, parse_constant=_json_constant_rejected)
    invariants = {
        "schema": TRAINING_RECEIPT_SCHEMA,
        "cdvae_commit": CDVAE_COMMIT,
        "source_sanitized": True,
        "source_tree_sha256": CDVAE_TREE_SHA256,
        "random_initialization": True,
        "pretrained_weights_used": False,
        "devices": FORMAL_DEVICES,
        "world_size": _WORLD_SIZE,
        "gpu_contract": GPU_CONTRACT,
        "structure_only": True,
        "property_labels_available": True,
        "property_labels_used": False,
        "conditioned_properties": [],
        "property": "scaled_lattice",
        "predict_property": False,
        "property_loss_weight": 0.0,
        "statistics_fit_split": "train_only",
        "gradient_split": "train_only",
        "batch_size_per_device": BATCH_SIZE_PER_DEVICE,
        "global_batch_size": GLOBAL_BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "teacher_forcing_max_epoch": TEACHER_FORCING_MAX_EPOCH,
        "optimizer": "Adam",
        "learning_rate": 1.0e-3,
        "lr_scheduler_enabled": True,
        "lr_scheduler": "ReduceLROnPlateau",
        "validation_role": "learning_rate_scheduler_only",
        "check_val_every_n_epoch": CHECK_VAL_EVERY_N_EPOCH,
        "validation_count": _EXPECTED_VALIDATION_COUNT,
        "validation_aggregation_policy": _VALIDATION_AGGREGATION_POLICY,
        "checkpoint_policy": "wall_clock_cutoff",
        "checkpoint_monitor": "wall_clock_cutoff",
        "fit_clock_boundary": FIT_CLOCK_BOUNDARY,
        "external_gemnet_scales_used": False,
        "gemnet_scale_policy": GEMNET_SCALE_POLICY,
        "gemnet_scale_count": GEMNET_SCALE_COUNT,
        "gemnet_scale_requires_grad": False,
        "gemnet_scale_artifact": GEMNET_SCALE_ARTIFACT,
        "gemnet_scale_json": {},
        "total_parameter_count": TOTAL_PARAMETER_COUNT,
        "trainable_parameter_count": TRAINABLE_PARAMETER_COUNT,
        "nontrainable_parameter_count": NONTRAINABLE_PARAMETER_COUNT,
        "external_graph_cache_used": False,
        "external_graph_cache_receipt_sha256": None,
        "graph_cache_policy": "build_from_staged_csv_inside_outer_budget",
        "direct_sampling": "one_sample_per_latent_no_selection",
        "generation_batch_size": 1_024,
        "train_rows": 27_136,
        "val_rows": _EXPECTED_VALIDATION_COUNT,
    }
    for key, expected in invariants.items():
        if manifest.get(key) != expected:
            raise RuntimeError(
                f"model_dir violates L1 invariant {key}: "
                f"expected {expected!r}, observed {manifest.get(key)!r}"
            )
    budget = manifest.get("budget_sec")
    if type(budget) is not int or budget <= 0 or budget > _MAX_TRAINING_BUDGET_SEC:
        raise RuntimeError("L1 manifest has an invalid training budget")
    elapsed = manifest.get("elapsed_sec")
    if (
        isinstance(elapsed, bool)
        or not isinstance(elapsed, (int, float))
        or not math.isfinite(float(elapsed))
        or float(elapsed) <= 0.0
        or float(elapsed) > float(budget)
    ):
        raise RuntimeError("L1 manifest has an invalid elapsed time")
    gpu_names = manifest.get("observed_gpu_names")
    if (
        not isinstance(gpu_names, list)
        or len(gpu_names) != _WORLD_SIZE
        or any(not isinstance(name, str) or not name.strip() for name in gpu_names)
    ):
        raise RuntimeError("L1 manifest does not bind exactly four observed CUDA names")
    runtime_budget = _positive_int(manifest.get("runtime_budget_sec"), "runtime_budget_sec")
    if runtime_budget > int(budget):
        raise RuntimeError("L1 manifest runtime budget exceeds its outer budget")
    runtime_elapsed = _finite_positive_number(
        manifest.get("runtime_elapsed_sec"), "runtime_elapsed_sec"
    )
    if runtime_elapsed > runtime_budget or runtime_elapsed > float(elapsed):
        raise RuntimeError("L1 manifest runtime elapsed time is inconsistent")
    terminal_epoch = manifest.get("terminal_epoch")
    if (
        isinstance(terminal_epoch, bool)
        or not isinstance(terminal_epoch, int)
        or terminal_epoch < 0
    ):
        raise RuntimeError("L1 manifest has an invalid terminal checkpoint epoch")
    terminal_step = _positive_int(
        manifest.get("terminal_global_step"), "terminal_global_step"
    )
    last_validation_loss = _finite_positive_number(
        manifest.get("last_validation_loss"), "last_validation_loss"
    )
    final_learning_rate = _finite_positive_number(
        manifest.get("final_learning_rate"), "final_learning_rate"
    )
    cutoff_elapsed = _finite_positive_number(
        manifest.get("fit_elapsed_sec_at_cutoff"), "fit_elapsed_sec_at_cutoff"
    )
    # Recipe-or-wall: validate the cutoff against the fit wall the runtime
    # actually enforced (recorded in the manifest; the owner recipe's
    # 7,200 s is its ceiling), not against the recipe constant.
    manifest_fit_wall = _finite_positive_number(
        manifest.get("fit_budget_sec"), "fit_budget_sec"
    )
    if manifest_fit_wall > FIT_BUDGET_SEC:
        raise RuntimeError("L1 manifest fit wall exceeds the owner recipe cutoff")
    if cutoff_elapsed < manifest_fit_wall or cutoff_elapsed > manifest_fit_wall + 60:
        raise RuntimeError("L1 manifest has an invalid wall-clock cutoff time")
    checkpoint_fit_elapsed = _finite_positive_number(
        manifest.get("checkpoint_saved_fit_elapsed_sec"),
        "checkpoint_saved_fit_elapsed_sec",
    )
    if (
        checkpoint_fit_elapsed < cutoff_elapsed
        or checkpoint_fit_elapsed > manifest_fit_wall + 300
    ):
        raise RuntimeError("L1 manifest has an invalid checkpoint fit time")
    checkpoint_elapsed = _finite_positive_number(
        manifest.get("checkpoint_saved_elapsed_sec"),
        "checkpoint_saved_elapsed_sec",
    )
    if checkpoint_elapsed > runtime_elapsed:
        raise RuntimeError("L1 manifest checkpoint timing exceeds runtime completion")
    for field in ("visible_manifest_sha256", "train_csv_sha256", "val_csv_sha256"):
        value = manifest.get(field)
        if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
            raise RuntimeError(f"L1 manifest has an invalid {field}")
    hashes = manifest.get("artifact_sha256")
    if not isinstance(hashes, Mapping):
        raise RuntimeError("L1 manifest has no artifact hash map")
    for name in _REQUIRED_HASHED_ARTIFACTS:
        path = model_dir / name
        if not path.is_file() or str(hashes.get(name, "")).lower() != sha256_file(path):
            raise RuntimeError(f"L1 model artifact is missing or altered: {name}")
    with (model_dir / GEMNET_SCALE_ARTIFACT).open("r", encoding="utf-8") as handle:
        scale_payload = json.load(handle, parse_constant=_json_constant_rejected)
    if scale_payload != {}:
        raise RuntimeError("L1 GemNet scale artifact must be an empty JSON object")

    with (model_dir / "runtime_result.json").open("r", encoding="utf-8") as handle:
        runtime = json.load(handle, parse_constant=_json_constant_rejected)
    # Recipe-or-wall: fit wall is range-checked (owner recipe is the ceiling);
    # both records must agree on the enforced value.
    runtime_fit_wall = runtime.get("fit_budget_sec")
    if (
        not isinstance(runtime_fit_wall, (int, float))
        or isinstance(runtime_fit_wall, bool)
        or not 0 < float(runtime_fit_wall) <= FIT_BUDGET_SEC
        or manifest.get("fit_budget_sec") != runtime_fit_wall
    ):
        raise RuntimeError("L1 fit wall records are inconsistent")
    runtime_cross_fields = {
        "schema": RUNTIME_RESULT_SCHEMA,
        "devices": FORMAL_DEVICES,
        "world_size": _WORLD_SIZE,
        "gpu_contract": GPU_CONTRACT,
        "observed_gpu_names": gpu_names,
        "budget_sec": runtime_budget,
        "fit_clock_boundary": FIT_CLOCK_BOUNDARY,
        "fit_elapsed_sec_at_cutoff": cutoff_elapsed,
        "checkpoint_saved_elapsed_sec": checkpoint_elapsed,
        "checkpoint_saved_fit_elapsed_sec": checkpoint_fit_elapsed,
        "batch_size_per_device": BATCH_SIZE_PER_DEVICE,
        "global_batch_size": GLOBAL_BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "teacher_forcing_max_epoch": TEACHER_FORCING_MAX_EPOCH,
        "check_val_every_n_epoch": CHECK_VAL_EVERY_N_EPOCH,
        "optimizer": "Adam",
        "learning_rate": 1.0e-3,
        "final_learning_rate": final_learning_rate,
        "lr_scheduler_enabled": True,
        "lr_scheduler": "ReduceLROnPlateau",
        "validation_role": "learning_rate_scheduler_only",
        "validation_count": _EXPECTED_VALIDATION_COUNT,
        "validation_aggregation_policy": _VALIDATION_AGGREGATION_POLICY,
        "checkpoint_policy": "wall_clock_cutoff",
        "checkpoint_monitor": "wall_clock_cutoff",
        "total_parameter_count": TOTAL_PARAMETER_COUNT,
        "trainable_parameter_count": TRAINABLE_PARAMETER_COUNT,
        "nontrainable_parameter_count": NONTRAINABLE_PARAMETER_COUNT,
        "external_graph_cache_used": False,
        "external_graph_cache_receipt_sha256": None,
        "graph_cache_policy": "build_from_staged_csv_inside_outer_budget",
        "terminal_epoch": terminal_epoch,
        "terminal_global_step": terminal_step,
        "last_validation_loss": last_validation_loss,
    }
    for field, expected in runtime_cross_fields.items():
        if runtime.get(field) != expected:
            raise RuntimeError(f"L1 runtime/manifest field mismatch: {field}")
    runtime_receipt_elapsed = _finite_positive_number(
        runtime.get("elapsed_sec"), "runtime elapsed_sec"
    )
    if not math.isclose(
        runtime_receipt_elapsed, runtime_elapsed, rel_tol=0.0, abs_tol=1.0e-12
    ):
        raise RuntimeError("L1 runtime/manifest elapsed time mismatch")
    return manifest


def _require_unit_gemnet_scales(model: Any, torch: Any) -> None:
    scale_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if name.endswith("scale_factor")
    ]
    scales = [parameter.detach() for parameter in scale_parameters]
    if (
        len(scale_parameters) != GEMNET_SCALE_COUNT
        or any(bool(parameter.requires_grad) for parameter in scale_parameters)
        or any(
            not torch.equal(value, torch.ones_like(value)) for value in scales
        )
    ):
        raise RuntimeError("L1 checkpoint must contain exactly 17 unfitted unit GemNet scales")


def _require_full_model_parameter_counts(model: Any) -> None:
    total = sum(int(parameter.numel()) for parameter in model.parameters())
    trainable = sum(
        int(parameter.numel())
        for parameter in model.parameters()
        if bool(parameter.requires_grad)
    )
    observed = (total, trainable, total - trainable)
    expected = (
        TOTAL_PARAMETER_COUNT,
        TRAINABLE_PARAMETER_COUNT,
        NONTRAINABLE_PARAMETER_COUNT,
    )
    if observed != expected:
        raise RuntimeError(
            "L1 checkpoint does not use the full upstream CDVAE architecture: "
            f"expected {expected}, observed {observed}"
        )


def _trusted_torch_load(torch: Any, path: Path) -> Any:
    """Load a receipt-hashed owner artifact across Torch 2.2--2.7 defaults."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # Torch releases before the weights_only keyword.
        return torch.load(path, map_location="cpu")


def _install_pyg_swish_compat(torch: Any) -> bool:
    """Restore PyG 1.x's removed ``nn.acts.swish`` import for pinned CDVAE."""
    try:
        import torch_geometric.nn.acts as acts
    except ModuleNotFoundError as exc:
        if exc.name != "torch_geometric.nn.acts":
            raise
        acts = ModuleType("torch_geometric.nn.acts")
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


def _tensor_to_list(value: Any) -> list[Any]:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    return list(value)


def _direct_sample_batches(
    model: Any,
    n: int,
    batch_size: int,
    ld_kwargs: Any,
) -> Iterable[tuple[int, Mapping[str, Any]]]:
    """Call upstream ``sample`` for exactly ``n`` latents, with no surplus pool."""
    remaining = int(n)
    while remaining:
        current = min(int(batch_size), remaining)
        yield current, model.sample(num_samples=current, ld_kwargs=ld_kwargs)
        remaining -= current


def _decode_sample_batch(
    sample: Mapping[str, Any],
    expected_slots: int,
    lattice_class: Any,
    structure_class: Any,
) -> list[Any | None]:
    """Decode in latent order and preserve malformed outputs as failed slots."""
    required = ("num_atoms", "lengths", "angles", "frac_coords", "atom_types")
    if any(key not in sample for key in required):
        return [None] * int(expected_slots)
    try:
        num_atoms = _tensor_to_list(sample["num_atoms"])
        lengths = _tensor_to_list(sample["lengths"])
        angles = _tensor_to_list(sample["angles"])
        frac_coords = _tensor_to_list(sample["frac_coords"])
        atom_types = _tensor_to_list(sample["atom_types"])
    except Exception:
        return [None] * int(expected_slots)

    slots: list[Any | None] = []
    offset = 0
    for index in range(int(expected_slots)):
        if index >= len(num_atoms):
            slots.append(None)
            continue
        try:
            raw_count = num_atoms[index]
            count = int(raw_count)
            if count < 0 or float(raw_count) != float(count):
                raise ValueError("invalid atom count")
            slot_lengths = [float(value) for value in lengths[index]]
            slot_angles = [float(value) for value in angles[index]]
            if len(slot_lengths) != 3 or len(slot_angles) != 3:
                raise ValueError("invalid lattice shape")
            end = offset + count
            if end > len(frac_coords) or end > len(atom_types):
                raise ValueError("truncated atom payload")
            coordinates = [
                [float(component) for component in row] for row in frac_coords[offset:end]
            ]
            if any(len(row) != 3 for row in coordinates):
                raise ValueError("invalid coordinate shape")
            species = [int(value) for value in atom_types[offset:end]]
            lattice = lattice_class.from_parameters(*(slot_lengths + slot_angles))
            slots.append(
                structure_class(
                    lattice=lattice,
                    species=species,
                    coords=coordinates,
                    coords_are_cartesian=False,
                )
            )
        except Exception:
            slots.append(None)
        finally:
            # Upstream concatenates atoms in num_atoms order. Even a slot whose
            # lattice/species is invalid still consumes its declared atom payload.
            try:
                offset += max(0, int(num_atoms[index]))
            except Exception:
                pass
    return slots


class Generator(_GeneratorABC):
    def __init__(
        self,
        model_dir: str | None = None,
        config: Mapping[str, Any] | None = None,
    ):
        super().__init__(model_dir=model_dir)
        self.config = dict(config or {})

    def generate(self, n: int, seed: int) -> list[Any | None]:
        requested = int(n)
        if requested < 0:
            raise ValueError("n must be non-negative")
        if not self.model_dir:
            raise FileNotFoundError(
                "L1 has no bundled/fallback weights; a fresh training model_dir is required"
            )
        model_dir = Path(self.model_dir).expanduser().resolve()
        training_manifest = _load_training_manifest(model_dir)
        if requested == 0:
            return []

        cdvae_root = verify_cdvae_root()
        os.environ["PROJECT_ROOT"] = str(cdvae_root)
        solution_dir = str(Path(__file__).resolve().parent)
        if solution_dir not in sys.path:
            sys.path.insert(0, solution_dir)
        if str(cdvae_root) not in sys.path:
            sys.path.insert(1, str(cdvae_root))

        # Match the pilot's deterministic CUDA boundary before importing torch
        # or any scientific module that may initialize CUDA.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        os.environ["PYTHONHASHSEED"] = str(int(seed))

        import hydra
        import numpy as np
        import torch
        from omegaconf import OmegaConf, open_dict
        from pymatgen.core.lattice import Lattice
        from pymatgen.core.structure import Structure

        if not torch.cuda.is_available():
            raise RuntimeError("L1 generation requires at least one visible CUDA device")
        _install_pyg_swish_compat(torch)

        cfg = OmegaConf.load(model_dir / "hparams.yaml")
        if str(cfg.model.decoder.scale_file) != GEMNET_SCALE_PLACEHOLDER:
            raise RuntimeError("L1 hparams do not use the receipt-bound GemNet scale placeholder")
        scale_path = model_dir / GEMNET_SCALE_ARTIFACT
        with open_dict(cfg):
            cfg.model.decoder.scale_file = str(scale_path)
        assert Path(str(cfg.model.decoder.scale_file)).resolve() == scale_path
        model = hydra.utils.instantiate(
            cfg.model,
            optim=cfg.optim,
            data=cfg.data,
            logging=cfg.logging,
            _recursive_=False,
        )
        checkpoint = _trusted_torch_load(torch, model_dir / "checkpoint.ckpt")
        state_dict = checkpoint.get("state_dict") if isinstance(checkpoint, Mapping) else None
        if not isinstance(state_dict, Mapping):
            raise RuntimeError("L1 checkpoint has no Lightning state_dict")
        if (
            checkpoint.get("epoch") != training_manifest["terminal_epoch"]
            or checkpoint.get("global_step")
            != training_manifest["terminal_global_step"]
        ):
            raise RuntimeError(
                "L1 checkpoint epoch/global_step disagrees with the training receipt"
            )
        model.load_state_dict(state_dict, strict=True)
        _require_unit_gemnet_scales(model, torch)
        _require_full_model_parameter_counts(model)
        model.lattice_scaler = _trusted_torch_load(
            torch, model_dir / "lattice_scaler.pt"
        )
        model.scaler = _trusted_torch_load(torch, model_dir / "prop_scaler.pt")
        model.eval()
        model.to(torch.device("cuda", 0))

        with (model_dir / "reference_config.json").open("r", encoding="utf-8") as handle:
            reference_config = json.load(
                handle, parse_constant=_json_constant_rejected
            )
        generation = reference_config["generation"]
        if generation != {
            "batch_size": 1_024,
            "n_step_each": 100,
            "step_lr": 1.0e-4,
            "min_sigma": 0.0,
            "save_traj": False,
            "disable_bar": True,
            "sampling_semantics": "one_direct_sample_per_latent_no_selection",
        }:
            raise RuntimeError("L1 sampling semantics are not the signed direct-sampling contract")
        batch_size = int(generation["batch_size"])
        ld_kwargs = SimpleNamespace(
            n_step_each=int(generation["n_step_each"]),
            step_lr=float(generation["step_lr"]),
            min_sigma=float(generation["min_sigma"]),
            save_traj=False,
            disable_bar=True,
        )

        # Model construction and checkpoint loading may consume RNG state.  The
        # signed generation seed therefore starts here, immediately before the
        # first direct sample.
        random.seed(int(seed))
        np.random.seed(int(seed) % (2**32))
        torch.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))
        if hasattr(torch, "use_deterministic_algorithms"):
            torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        structures: list[Any | None] = []
        with torch.inference_mode():
            for current, sample in _direct_sample_batches(
                model, requested, batch_size, ld_kwargs
            ):
                structures.extend(
                    _decode_sample_batch(sample, current, Lattice, Structure)
                )
        if len(structures) != requested:
            raise RuntimeError("internal direct-sampling cardinality violation")
        return structures
