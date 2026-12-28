"""Owner-side L2 MatterGen-MP reference rung.

The model is trained from scratch on the canonical MP-20 visible-v3 train split
under the recorded reference budget. Labels are present in that registry, but
the MatterGen base configuration is hard-locked to ``properties=[]``. The
checkpoint lives only in the maintainer-side reference asset
(regenerate/restore for v4 signing; see README.md) and is absent from the
live-agent workspace. Its owner-side pinned MatterGen framework is an
intentional frozen-rung boundary, not an agent entitlement. Sampling is
deterministic in the given seed.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List
from pymatgen.core.structure import Structure
from interface import Generator as _GeneratorABC

_HERE = os.path.dirname(os.path.abspath(__file__))
_TASK_ALLOWED_ATOMIC_NUMBERS = sorted(
    set(range(1, 85)) - {2, 10, 18, 36, 43, 54, 61}
)
_TASK_ELEMENT_MASK_OVERRIDE = (
    "++lightning_module.diffusion_module.model.element_mask_func="
    "{_target_:'mattergen.denoiser.mask_disallowed_elements',_partial_:True}"
)
_TRAINING_RECEIPT_SCHEMA = (
    "task.crystalgen_sun.l2_training_receipt.v2"
)
_MATTERGEN_COMMIT = "a245cf2b7538eea6d873e6430b0e30c56d26c60e"
# Outer wall recorded by the trainer: the 7,200 s training contract plus the
# verifier's data-preparation allowance (spec caps that allowance at 1,800 s).
# The fit itself is separately bounded by _FIT_BUDGET_SEC.
_MAX_OUTER_BUDGET_SEC = 9_000
_FIT_BUDGET_SEC = 7_200
# Must stay equal to train.py's FIT_OVERSHOOT_TOLERANCE_SEC: the producer and
# the consumer of fit_elapsed_sec have to accept the same range, or training
# writes a receipt that generation then refuses.
_FIT_OVERSHOOT_TOLERANCE_SEC = 600
_FORMAL_DEVICES = 4
_FORMAL_EPOCHS = 580
_STEPS_PER_EPOCH = 53
_EXPECTED_GLOBAL_STEP = 30_740
_BATCH_SIZE_PER_DEVICE = 128
_GLOBAL_BATCH_SIZE = 512
_GRADIENT_ACCUMULATION_STEPS = 1
_MODEL_WIDTH = 512
_TOTAL_PARAMETERS = 44_562_043
_TRAINABLE_PARAMETERS = 44_562_021
_SAMPLER_PRIOR_SOURCE = "canonical_train_split_only"
_PRETRANSFORMED_CACHE_SCHEMA = (
    "task.crystalgen_sun.l2_pretransformed_cache.v1"
)
_PRETRANSFORMED_CACHE_POLICY = (
    "official_polar_once_with_dead_conditional_rng_compat_v1"
)
_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}\Z")
_GEMNET_SCALE_RELATIVE_PATH = Path(
    "mattergen/common/gemnet/gemnet-dT.json"
)
_GEMNET_SCALE_SOURCE_SHA256 = (
    "ca3d163bab055381827226140568f3bef7eaac187cebd76878e0b63e9e442356"
)
_GEMNET_SCALE_POLICY = "fresh_unfitted_unit_scales"
_GEMNET_SCALE_PARAMETER_NAMES = (
    "diffusion_module.model.gemnet.out_blocks.0.scale_sum.scale_factor",
    "diffusion_module.model.gemnet.out_blocks.0.scale_rbf_F.scale_factor",
    "diffusion_module.model.gemnet.out_blocks.1.scale_sum.scale_factor",
    "diffusion_module.model.gemnet.out_blocks.1.scale_rbf_F.scale_factor",
    "diffusion_module.model.gemnet.out_blocks.2.scale_sum.scale_factor",
    "diffusion_module.model.gemnet.out_blocks.2.scale_rbf_F.scale_factor",
    "diffusion_module.model.gemnet.out_blocks.3.scale_sum.scale_factor",
    "diffusion_module.model.gemnet.out_blocks.3.scale_rbf_F.scale_factor",
    "diffusion_module.model.gemnet.out_blocks.4.scale_sum.scale_factor",
    "diffusion_module.model.gemnet.out_blocks.4.scale_rbf_F.scale_factor",
    "diffusion_module.model.gemnet.int_blocks.0.trip_interaction.scale_rbf.scale_factor",
    "diffusion_module.model.gemnet.int_blocks.0.trip_interaction.scale_cbf_sum.scale_factor",
    "diffusion_module.model.gemnet.int_blocks.0.atom_update.scale_sum.scale_factor",
    "diffusion_module.model.gemnet.int_blocks.1.trip_interaction.scale_rbf.scale_factor",
    "diffusion_module.model.gemnet.int_blocks.1.trip_interaction.scale_cbf_sum.scale_factor",
    "diffusion_module.model.gemnet.int_blocks.1.atom_update.scale_sum.scale_factor",
    "diffusion_module.model.gemnet.int_blocks.2.trip_interaction.scale_rbf.scale_factor",
    "diffusion_module.model.gemnet.int_blocks.2.trip_interaction.scale_cbf_sum.scale_factor",
    "diffusion_module.model.gemnet.int_blocks.2.atom_update.scale_sum.scale_factor",
    "diffusion_module.model.gemnet.int_blocks.3.trip_interaction.scale_rbf.scale_factor",
    "diffusion_module.model.gemnet.int_blocks.3.trip_interaction.scale_cbf_sum.scale_factor",
    "diffusion_module.model.gemnet.int_blocks.3.atom_update.scale_sum.scale_factor",
)
_GEMNET_SCALE_COUNT = len(_GEMNET_SCALE_PARAMETER_NAMES)


def _mattergen_root() -> Path:
    """Locate and verify the owner-mounted MatterGen source before import."""
    package = Path(
        os.environ.get("PROJECT_ROOT", "/opt/mattergen/mattergen")
    ).expanduser().resolve()
    if package.name != "mattergen" or not (
        package / "conf" / "default.yaml"
    ).is_file():
        raise FileNotFoundError(f"pinned MatterGen package is missing: {package}")
    root = package.parent
    completed = subprocess.run(
        [
            "/usr/bin/git",
            "-c",
            f"safe.directory={root}",
            "-C",
            str(root),
            "rev-parse",
            "--verify",
            "HEAD",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
        env={
            "PATH": "/usr/bin:/bin",
            "HOME": "/nonexistent",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
        },
    )
    if (
        completed.returncode != 0
        or completed.stdout.strip().lower() != _MATTERGEN_COMMIT
    ):
        raise RuntimeError("MatterGen source is not at the signed L2 commit")
    _verify_unit_scale_source(root)
    return root


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_constant_rejected(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def _parameter_names_sha256(names: list[str]) -> str:
    payload = json.dumps(
        sorted(names), ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _verify_unit_scale_source(mattergen_root: Path) -> Path:
    path = mattergen_root / _GEMNET_SCALE_RELATIVE_PATH
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"fresh MatterGen GemNet scale source missing: {path}")
    if _sha256(str(path)) != _GEMNET_SCALE_SOURCE_SHA256:
        raise RuntimeError("MatterGen GemNet scale source is not the sealed empty JSON")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle, parse_constant=_json_constant_rejected)
    if payload != {}:
        raise RuntimeError("MatterGen GemNet scale source must be an empty JSON object")
    return path


def _require_unit_gemnet_scales(model, torch_module, automatic_fit_cls) -> list[str]:
    if automatic_fit_cls.fitting_mode is not False:
        raise RuntimeError("MatterGen AutomaticFit must remain disabled")
    scales = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if name.endswith("scale_factor")
    ]
    if len(scales) != _GEMNET_SCALE_COUNT:
        raise RuntimeError(
            f"MatterGen model has {len(scales)} GemNet scales; "
            f"expected {_GEMNET_SCALE_COUNT}"
        )
    for name, parameter in scales:
        if bool(parameter.requires_grad):
            raise RuntimeError(f"MatterGen GemNet scale is trainable: {name}")
        value = parameter.detach()
        if not bool(torch_module.equal(value, torch_module.ones_like(value))):
            raise RuntimeError(f"MatterGen GemNet scale is not unit-valued: {name}")
    names = sorted(name for name, _parameter in scales)
    if len(set(names)) != _GEMNET_SCALE_COUNT:
        raise RuntimeError("MatterGen GemNet scale parameter names are not unique")
    if names != sorted(_GEMNET_SCALE_PARAMETER_NAMES):
        raise RuntimeError("MatterGen GemNet scale parameter inventory is unexpected")
    return names


def _verify_fresh_training_receipt(model_dir: str) -> dict:
    """Fail closed unless ``model_dir`` is one sealed fresh L2 training run."""
    receipt_path = os.path.join(model_dir, "training_receipt.json")
    if not os.path.isfile(receipt_path):
        raise FileNotFoundError(
            "L2 fresh model_dir is missing training_receipt.json"
        )
    try:
        with open(receipt_path, encoding="utf-8") as handle:
            receipt = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("L2 training receipt is not valid JSON") from exc
    if not isinstance(receipt, dict):
        raise ValueError("L2 training receipt must be a JSON object")

    if receipt.get("schema") != _TRAINING_RECEIPT_SCHEMA:
        raise ValueError("L2 training receipt has the wrong schema")
    if receipt.get("mattergen_commit") != _MATTERGEN_COMMIT:
        raise ValueError("L2 training receipt has the wrong MatterGen commit")
    if receipt.get("random_initialization") is not True:
        raise ValueError("L2 training receipt does not prove random initialization")
    if receipt.get("pretrained_weights_used") is not False:
        raise ValueError("L2 training receipt does not exclude pretrained weights")
    if receipt.get("structure_only") is not True:
        raise ValueError("L2 training receipt does not prove structure-only training")
    property_invariants = {
        "property_labels_available": True,
        "property_labels_used": False,
        "conditioned_properties": [],
    }
    for field, expected in property_invariants.items():
        if receipt.get(field) != expected:
            raise ValueError(f"L2 training receipt has invalid {field}")
    # Recipe-or-wall: a wall_curtailed receipt (honest degradation on
    # slower-than-contract GPUs) carries the observed fit budget and step
    # counts instead of the exact H200 recipe values; those are range-checked
    # below instead of equality-checked here.
    wall_curtailed = receipt.get("wall_curtailed") is True
    # Owner smoke path: a quick-mode receipt never satisfies the formal recipe
    # (single device, one epoch). Skip the recipe equalities only when the live
    # environment opted into quick mode AND the receipt does not itself claim a
    # complete formal recipe. Formal verification never sets TASK_RETRAIN_QUICK,
    # so a fabricated receipt cannot reach this branch.
    #
    # The gate deliberately does NOT require `formal_recipe_complete is False`
    # nor `not wall_curtailed`: train.py only emits the recipe block (and hence
    # that field) when require_formal_recipe is set, so a genuine quick receipt
    # omits it entirely, and a one-epoch run is always wall_curtailed. Requiring
    # either made the two escape hatches mutually exclusive and broke owner
    # smoke generation outright.
    quick_smoke = (
        receipt.get("formal_recipe_complete") is not True
        and os.environ.get("TASK_RETRAIN_QUICK") == "1"
    )
    recipe_invariants = {
        "devices": _FORMAL_DEVICES,
        "steps_per_epoch": _STEPS_PER_EPOCH,
        "batch_size_per_device": _BATCH_SIZE_PER_DEVICE,
        "global_batch_size": _GLOBAL_BATCH_SIZE,
        "gradient_accumulation_steps": _GRADIENT_ACCUMULATION_STEPS,
        "validation_enabled": False,
        "limit_val_batches": 0,
        "model_width": _MODEL_WIDTH,
        "total_parameters": _TOTAL_PARAMETERS,
        "trainable_parameters": _TRAINABLE_PARAMETERS,
        "pretransformed_cache_policy": _PRETRANSFORMED_CACHE_POLICY,
        "runtime_lattice_transform_count": 0,
        "chemical_system_materialized": False,
        "dead_conditional_dropout_rng_preserved": True,
    }
    if not quick_smoke:
        for field, expected in recipe_invariants.items():
            observed = receipt.get(field)
            if isinstance(expected, bool):
                valid = observed is expected
            elif isinstance(expected, int):
                valid = type(observed) is int and observed == expected
            else:
                valid = observed == expected
            if not valid:
                raise ValueError(f"L2 training receipt has invalid {field}")
        fit_budget = receipt.get("fit_budget_sec")
        completed = receipt.get("completed_epochs")
        step_count = receipt.get("global_step")
        if not wall_curtailed:
            if (
                type(fit_budget) is not int
                or not 0 < fit_budget <= _FIT_BUDGET_SEC
                or completed != _FORMAL_EPOCHS
                or step_count != _EXPECTED_GLOBAL_STEP
            ):
                raise ValueError("L2 training receipt does not match the recipe")
        else:
            if (
                type(fit_budget) is not int
                or not 0 < fit_budget <= _FIT_BUDGET_SEC
                or type(completed) is not int
                or not 0 <= completed < _FORMAL_EPOCHS
                or type(step_count) is not int
                or not 0 < step_count < _EXPECTED_GLOBAL_STEP
            ):
                raise ValueError(
                    "L2 wall-curtailed training receipt is inconsistent"
                )
    budget = receipt.get("outer_budget_sec")
    if (
        type(budget) is not int
        or budget <= 0
        or budget > _MAX_OUTER_BUDGET_SEC
    ):
        raise ValueError("L2 training receipt has an invalid outer budget")
    elapsed = receipt.get("outer_elapsed_sec")
    if (
        isinstance(elapsed, bool)
        or not isinstance(elapsed, (int, float))
        or not math.isfinite(float(elapsed))
        or float(elapsed) < 0.0
        or float(elapsed) > float(budget)
    ):
        raise ValueError("L2 training receipt has an invalid outer elapsed time")
    fit_elapsed = receipt.get("fit_elapsed_sec")
    if (
        isinstance(fit_elapsed, bool)
        or not isinstance(fit_elapsed, (int, float))
        or not math.isfinite(float(fit_elapsed))
        or float(fit_elapsed) <= 0.0
        # Same overshoot tolerance as the two producer-side checks in train.py.
        # fit_elapsed brackets trainer startup and the terminal save as well as
        # the epoch loop, so on a busy host a completed run measures over the
        # budget; without the tolerance here the receipt was written happily
        # and then rejected at generation time, scoring a finished model zero.
        or float(fit_elapsed) > float(
            _FIT_BUDGET_SEC + _FIT_OVERSHOOT_TOLERANCE_SEC
        )
    ):
        raise ValueError("L2 training receipt has an invalid fit elapsed time")
    if receipt.get("sampler_prior_source") != _SAMPLER_PRIOR_SOURCE:
        raise ValueError("L2 training receipt has the wrong sampler-prior source")
    preprocessing = receipt.get("preprocessing_evidence")
    preprocessing_invariants = {
        "schema": _PRETRANSFORMED_CACHE_SCHEMA,
        "policy": _PRETRANSFORMED_CACHE_POLICY,
        "structure_count": 27_136,
        "runtime_lattice_transform_count": 0,
        "chemical_system_materialized": False,
        "dead_conditional_dropout_rng_preserved": True,
    }
    if not isinstance(preprocessing, dict):
        raise ValueError("L2 training receipt has no preprocessing evidence")
    for field, expected in preprocessing_invariants.items():
        if preprocessing.get(field) != expected:
            raise ValueError(
                f"L2 training receipt has invalid preprocessing {field}"
            )
    for field in ("raw_cell_sha256", "pretransformed_cell_sha256"):
        value = preprocessing.get(field)
        if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
            raise ValueError(
                f"L2 training receipt has invalid preprocessing {field}"
            )
    scale_invariants = {
        "external_gemnet_scales_used": False,
        "gemnet_scale_policy": _GEMNET_SCALE_POLICY,
        "gemnet_scale_source_sha256": _GEMNET_SCALE_SOURCE_SHA256,
        "gemnet_scale_json": {},
        "gemnet_scale_count": _GEMNET_SCALE_COUNT,
        "gemnet_scale_requires_grad": False,
        "gemnet_automatic_fit_enabled": False,
    }
    for field, expected in scale_invariants.items():
        if receipt.get(field) != expected:
            raise ValueError(f"L2 training receipt has invalid {field}")
    parameter_names_sha256 = receipt.get("gemnet_scale_parameter_names_sha256")
    if (
        not isinstance(parameter_names_sha256, str)
        or _SHA256_PATTERN.fullmatch(parameter_names_sha256) is None
    ):
        raise ValueError(
            "L2 training receipt has invalid gemnet_scale_parameter_names_sha256"
        )

    # These source digests bind the run to a concrete visible-data release.
    for field in (
        "manifest_sha256",
        "train_csv_sha256",
        "val_csv_sha256",
    ):
        value = receipt.get(field)
        if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
            raise ValueError(f"L2 training receipt has an invalid {field}")

    # These content hashes turn the receipt into a seal over the exact model
    # bundle consumed below, rather than an unauthenticated training claim.
    artifacts = {
        "checkpoint_sha256": os.path.join(
            model_dir, "checkpoints", "last.ckpt"
        ),
        "config_sha256": os.path.join(model_dir, "config.yaml"),
        "sampling_priors_sha256": os.path.join(
            model_dir, "sampling_priors.json"
        ),
    }
    for field, path in artifacts.items():
        expected = receipt.get(field)
        if not isinstance(expected, str) or _SHA256_PATTERN.fullmatch(expected) is None:
            raise ValueError(f"L2 training receipt has an invalid {field}")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"L2 fresh model_dir is missing {path}")
        if _sha256(path) != expected.lower():
            raise ValueError(f"L2 fresh model bundle does not match {field}")
    return receipt


def _load_train_atom_count_prior(model_dir: str) -> tuple[str, dict[int, float]]:
    """Load and bind the sampler prior produced from the train split cache."""
    priors_path = os.path.join(model_dir, "sampling_priors.json")
    if not os.path.isfile(priors_path):
        raise FileNotFoundError(
            "L2 fresh model_dir is missing sampling_priors.json"
        )
    receipt = _verify_fresh_training_receipt(model_dir)
    with open(priors_path, encoding="utf-8") as handle:
        priors = json.load(handle)
    digest = _sha256(priors_path)
    if (
        priors.get("schema")
        != "task.crystalgen_sun.train_structure_priors.v1"
        or priors.get("source_split") != "train"
        or type(priors.get("row_count")) is not int
        or priors.get("row_count") != 27_136
        or receipt.get("sampler_prior_source")
        != _SAMPLER_PRIOR_SOURCE
        or str(receipt.get("sampling_priors_sha256", "")).lower() != digest
    ):
        raise ValueError("L2 sampler priors are not bound to the canonical train split")
    raw = priors.get("atom_count_probability")
    if not isinstance(raw, dict) or not raw:
        raise ValueError("L2 sampler has no train-derived atom-count prior")
    distribution: dict[int, float] = {}
    try:
        for key, value in raw.items():
            atom_count = int(key)
            probability = float(value)
            if (
                not 1 <= atom_count <= 20
                or atom_count in distribution
                or not math.isfinite(probability)
                or probability <= 0.0
            ):
                raise ValueError
            distribution[atom_count] = probability
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("L2 train-derived atom-count prior is invalid") from exc
    if abs(sum(distribution.values()) - 1.0) > 1e-12:
        raise ValueError("L2 train-derived atom-count prior is not normalized")
    return f"TASK_MP20_TRAIN_{digest[:16].upper()}", distribution


class Generator(_GeneratorABC):
    def generate(self, n: int, seed: int) -> List[Structure]:
        """Sample the headline batch across the contract's four devices.

        Upstream samples the whole batch from one stream on one GPU, which
        leaves three of the four contract devices idle. Shard the batch so
        each device samples its own share; the model, prior, element mask
        and per-structure procedure are unchanged.
        """
        from generate_sharded import generate_sharded

        return generate_sharded(
            os.path.abspath(self.model_dir or os.path.join(_HERE, 'model')),
            int(n),
            int(seed),
        )

    def sample_locally(self, n: int, seed: int) -> List[Structure]:
        mattergen_root = _mattergen_root()
        os.environ["PROJECT_ROOT"] = str(mattergen_root / "mattergen")
        if str(mattergen_root) not in sys.path:
            sys.path.insert(0, str(mattergen_root))
        import torch
        from mattergen.common.utils.data_classes import MatterGenCheckpointInfo
        from mattergen.common.data.num_atoms_distribution import NUM_ATOMS_DISTRIBUTIONS
        from mattergen.common.gemnet.layers.scaling import AutomaticFit
        from mattergen.common.utils.globals import SELECTED_ATOMIC_NUMBERS
        from mattergen.generator import CrystalGenerator
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        random.seed(int(seed))
        try:
            import numpy as np
            np.random.seed(int(seed) % (2**32 - 1))
        except Exception:
            pass
        checkpoint_dir = os.path.abspath(self.model_dir or os.path.join(_HERE, 'model'))
        checkpoint = os.path.join(checkpoint_dir, "checkpoints", "last.ckpt")
        config = os.path.join(checkpoint_dir, "config.yaml")
        if not os.path.isfile(checkpoint) or not os.path.isfile(config):
            raise FileNotFoundError(
                "L2 requires config.yaml and checkpoints/last.ckpt under "
                f"the fresh model_dir; got {checkpoint_dir}"
            )
        training_receipt = _verify_fresh_training_receipt(checkpoint_dir)
        prior_name, prior_distribution = _load_train_atom_count_prior(checkpoint_dir)
        # MatterGen's only built-in default is ALEX_MP_20. Register the sealed
        # train-only distribution under a content-derived name so sampling
        # never imports an external/fitted prior.
        NUM_ATOMS_DISTRIBUTIONS[prior_name] = prior_distribution
        # Upstream MatterGen's default selected-element list stops at Bi (83),
        # while this task also permits Po (84). Mutate the shared list in place
        # before model construction and use the upstream logit-mask hook with
        # the task's exact legal set.
        SELECTED_ATOMIC_NUMBERS[:] = _TASK_ALLOWED_ATOMIC_NUMBERS
        ci = MatterGenCheckpointInfo(
            model_path=checkpoint_dir,
            load_epoch="last",
            config_overrides=[_TASK_ELEMENT_MASK_OVERRIDE],
            strict_checkpoint_loading=True,
        )
        bs = min(64, n)
        nb = max(1, (n + bs - 1) // bs)
        gen = CrystalGenerator(
            checkpoint_info=ci,
            batch_size=bs,
            num_batches=nb,
            num_atoms_distribution=prior_name,
            record_trajectories=False,
        )
        # Force the strict checkpoint reload before sampling, then verify that
        # neither source construction nor state loading introduced an external
        # or trainable GemNet normalization state.
        gen.prepare()
        scale_names = _require_unit_gemnet_scales(gen.model, torch, AutomaticFit)
        if _parameter_names_sha256(scale_names) != training_receipt[
            "gemnet_scale_parameter_names_sha256"
        ]:
            raise RuntimeError(
                "L2 strict reload GemNet scale inventory disagrees with its receipt"
            )
        output_dir = tempfile.mkdtemp(prefix=f"mattergen_l2_{int(seed)}_")
        try:
            out = gen.generate(output_dir=output_dir)
            return list(out)[:n]
        finally:
            shutil.rmtree(output_dir, ignore_errors=True)


# --- Task-environment binding (formerly the thin oracle wrapper) -------------
from mattergen_runtime import sealed_mattergen_root as _sealed_mattergen_root

_L2_SOLUTION_DIR = Path(__file__).resolve().parent


def _sealed_root() -> Path:
    return _sealed_mattergen_root(_L2_SOLUTION_DIR)


_mattergen_root = _sealed_root
