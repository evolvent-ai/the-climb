#!/usr/bin/env python3
"""Directly sample a sealed CrystalGen L3 research checkpoint.

This is an owner-side research utility.  It deliberately emits one fixed slot
per requested trajectory: failed sampling or deterministic decode leaves a
``null`` in ``structures.json`` and a matching failure record in
``manifest.json``.  It never retries, over-samples, ranks, or backfills.
"""

from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from crystalgen_l3.provenance import (
    EMPTY_GEMNET_SCALE_SHA256,
    MAX_TRAIN_SECONDS,
    OVERLAY_SOURCE_SCHEMA,
    RUNTIME_SOURCE_DIRNAME,
    prepare_sanitized_imports,
    seal_overlay_source,
    verify_sanitized_runtime_source,
)


HERE = Path(__file__).resolve().parent
# This module lives inside the crystalgen_l3 package; the sealed overlay root
# is the directory that contains that package.
OVERLAY_ROOT = HERE.parent
DEFAULT_MATTERGEN_ROOT = Path("/tmp/mattergen-mp20-official")
LEGACY_RECEIPT_SCHEMA = (
    "hundred_climbs.crystalgen_sun.l3_research_run.v1"
)
PREPROCESSING_INELIGIBLE_RECEIPT_SCHEMA = (
    "hundred_climbs.crystalgen_sun.l3_research_run.v2"
)
RECEIPT_SCHEMA = "hundred_climbs.crystalgen_sun.l3_research_run.v3"
OUTPUT_SCHEMA = "hundred_climbs.crystalgen_sun.l3_direct_generation.v1"
ELEMENT_MASK_EVIDENCE_SCHEMA = (
    "hundred_climbs.crystalgen_sun.l3_element_mask_policy.v1"
)
ORBDIFF_GENERATION_EVIDENCE_SCHEMA = (
    "hundred_climbs.crystalgen_sun.orbdiff_generation_disable.v1"
)
MIRAGE_SLOT_COUNT = 20
LOCAL_MIRAGE_SLOT_POLICY = "local_slack_v1"
MASK_ATOM = 101
NULL_ATOM = 0
SAMPLING_STEPS = 1_000
MAX_REQUESTS = 10_000
MP20_NUM_ATOMS_SHA256 = (
    "b14e95af8a6b7dcb3b55b97deadffab4a29c29add00864239ed90a760af1e0e4"
)
MP20_ATOM_COUNT_HISTOGRAM = (
    66,
    590,
    557,
    4_177,
    1_315,
    2_328,
    596,
    2_156,
    956,
    2_737,
    361,
    2_573,
    585,
    1_746,
    388,
    1_729,
    264,
    1_415,
    287,
    2_310,
)
MP20_ATOM_COUNT_TOTAL = 27_136
MP20_ATOM_COUNT_SUPPORT = tuple(range(1, MIRAGE_SLOT_COUNT + 1))


def expected_train_atom_count_prior_evidence() -> dict[str, Any]:
    """Return the exact public MP-20 train atom-count marginal."""

    return {
        "source": "visible_train_cache_only",
        "source_split": "train",
        "num_atoms_sha256": MP20_NUM_ATOMS_SHA256,
        "row_count": MP20_ATOM_COUNT_TOTAL,
        "support": list(MP20_ATOM_COUNT_SUPPORT),
        "histogram": list(MP20_ATOM_COUNT_HISTOGRAM),
        "probability": {
            str(atom_count): (
                MP20_ATOM_COUNT_HISTOGRAM[atom_count - 1]
                / MP20_ATOM_COUNT_TOTAL
            )
            for atom_count in MP20_ATOM_COUNT_SUPPORT
        },
    }


def validate_train_atom_count_prior_evidence(value: Any) -> None:
    """Fail closed unless an artifact records the exact sealed train marginal."""

    expected = expected_train_atom_count_prior_evidence()
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(
            "train atom-count prior has an ambiguous field set"
        )
    if value != expected:
        raise ValueError(
            "train atom-count prior differs from sealed MP-20 histogram"
        )


def _uses_mirage(family: str) -> bool:
    return family in {"mirage", "mirage_quotient_torus_flow"}


def _uses_local_mirage(candidate_definition: dict[str, Any]) -> bool:
    return (
        candidate_definition.get("family") == "mirage"
        and candidate_definition.get("slot_policy")
        == LOCAL_MIRAGE_SLOT_POLICY
    )


def _uses_torus_flow(family: str) -> bool:
    return family in {
        "quotient_torus_flow",
        "quotient_torus_metric27",
        "mirage_quotient_torus_flow",
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_regular_file(path: Path, label: str) -> Path:
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"{label} is not one regular file: {path}")
    return path


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    _require_regular_file(path, label)

    def reject_constant(value: str) -> None:
        raise ValueError(f"{label} contains non-finite JSON: {value}")

    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle, parse_constant=reject_constant)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _git_head(root: Path) -> str:
    completed = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return completed.stdout.strip().lower()


def _prepare_imports(
    runtime_root: Path, upstream_root: Path | None = None
) -> None:
    prepare_sanitized_imports(
        runtime_root=runtime_root,
        upstream_root=upstream_root or runtime_root,
        overlay_root=OVERLAY_ROOT,
    )


def _config_hash(config: Any, omega_conf: Any) -> str:
    payload = omega_conf.to_yaml(
        config, resolve=True, sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _prepare_generation_model_config(
    config: Any,
    candidate_definition: dict[str, Any],
) -> tuple[Any, dict[str, Any], dict[str, Any] | None]:
    """Apply the mask and remove any training-only OrbDiff target wrapper."""

    from omegaconf import OmegaConf, open_dict

    from crystalgen_l3.train_candidate import (
        ORBDIFF_LIGHTNING_TARGET,
        ORBDIFF_LOSS_TARGET,
        candidate_uses_orbdiff,
        require_candidate_element_mask_config,
        require_orbdiff_config,
    )

    require_candidate_element_mask_config(
        config, candidate_definition, phase="training"
    )
    training_seed = int(
        config.lightning_module.diffusion_module.loss_fn.get(
            "orbit_seed", 0
        )
    )
    if candidate_uses_orbdiff(candidate_definition):
        from crystalgen_l3.train_candidate import ORBDIFF_SEED_OFFSET

        training_seed -= ORBDIFF_SEED_OFFSET
        require_orbdiff_config(
            config,
            candidate_definition,
            training_seed=training_seed,
        )
    generation_config = copy.deepcopy(config)
    policy = candidate_definition["element_mask_policy"]
    with open_dict(generation_config):
        generation_config.lightning_module.diffusion_module.model[
            "element_mask_func"
        ] = copy.deepcopy(policy["generation_config"])
        if candidate_uses_orbdiff(candidate_definition):
            generation_config.lightning_module._target_ = (
                "mattergen.diffusion.lightning_module."
                "DiffusionLightningModule"
            )
            generation_config.lightning_module.diffusion_module.loss_fn = {
                "_target_": "mattergen.common.loss.MaterialsLoss",
                "reduce": "sum",
                "d3pm_hybrid_lambda": 0.01,
                "weights": {
                    "cell": 1.0,
                    "pos": 0.1,
                    "atomic_numbers": 1.0,
                },
            }
    require_candidate_element_mask_config(
        generation_config, candidate_definition, phase="generation"
    )
    orbdiff_evidence = None
    if candidate_uses_orbdiff(candidate_definition):
        generated_loss = (
            generation_config.lightning_module.diffusion_module.loss_fn
        )
        if (
            str(config.lightning_module._target_)
            != ORBDIFF_LIGHTNING_TARGET
            or str(
                config.lightning_module.diffusion_module.loss_fn._target_
            )
            != ORBDIFF_LOSS_TARGET
            or str(generation_config.lightning_module._target_)
            != (
                "mattergen.diffusion.lightning_module."
                "DiffusionLightningModule"
            )
            or str(generated_loss._target_)
            != "mattergen.common.loss.MaterialsLoss"
            or {
                str(key): float(value)
                for key, value in generated_loss.weights.items()
            }
            != {"cell": 1.0, "pos": 0.1, "atomic_numbers": 1.0}
        ):
            raise RuntimeError("OrbDiff generation disable is not exact")
        orbdiff_evidence = {
            "schema": ORBDIFF_GENERATION_EVIDENCE_SCHEMA,
            "candidate_declaration": copy.deepcopy(
                candidate_definition["orbdiff_wn"]
            ),
            "training_only_target_replacement": True,
            "training_lightning_target": ORBDIFF_LIGHTNING_TARGET,
            "training_loss_target": ORBDIFF_LOSS_TARGET,
            "generation_lightning_target": (
                "mattergen.diffusion.lightning_module."
                "DiffusionLightningModule"
            ),
            "generation_loss_target": "mattergen.common.loss.MaterialsLoss",
            "official_field_weights": {
                "cell": 1.0,
                "pos": 0.1,
                "atomic_numbers": 1.0,
            },
            "custom_sampler_installed": False,
            "custom_generation_state_installed": False,
            "strict_checkpoint_restore": True,
            "training_config_sha256": _config_hash(config, OmegaConf),
            "generation_model_config_sha256": _config_hash(
                generation_config, OmegaConf
            ),
        }
    return generation_config, {
        "schema": ELEMENT_MASK_EVIDENCE_SCHEMA,
        "candidate_declaration": copy.deepcopy(policy),
        "training_config_sha256": _config_hash(config, OmegaConf),
        "generation_model_config_sha256": _config_hash(
            generation_config, OmegaConf
        ),
        "generation_override_applied": (
            policy["training_config"] != policy["generation_config"]
        ),
    }, orbdiff_evidence


def _unwrap_partial(value: Any) -> Any:
    while isinstance(value, functools.partial):
        value = value.func
    return value


def _verify_runtime_element_mask(
    model: Any,
    candidate_definition: dict[str, Any],
) -> dict[str, Any]:
    """Require the exact declared callable on an eval-mode denoiser."""

    from mattergen.denoiser import mask_disallowed_elements

    from crystalgen_l3.mirage import mask_mirage_logits

    target = candidate_definition["element_mask_policy"][
        "generation_config"
    ]["_target_"]
    expected_by_target = {
        "mattergen.denoiser.mask_disallowed_elements": (
            mask_disallowed_elements
        ),
        "crystalgen_l3.mirage.mask_mirage_logits": mask_mirage_logits,
    }
    expected = expected_by_target.get(str(target))
    if expected is None:
        raise RuntimeError("candidate declares an unknown element-mask target")
    try:
        denoiser = model.diffusion_module.model
        observed = denoiser.element_mask_func
    except AttributeError as exc:
        raise RuntimeError(
            "restored denoiser has no element-mask callable"
        ) from exc
    if (
        not isinstance(observed, functools.partial)
        or _unwrap_partial(observed) is not expected
        or observed.args
        or observed.keywords
    ):
        raise RuntimeError(
            "restored denoiser did not install the declared element mask"
        )
    if model.training or denoiser.training:
        raise RuntimeError(
            "generation element mask was checked before model.eval()"
        )
    return {
        "verified_applied": True,
        "runtime_phase": "sampling",
        "model_training": False,
        "denoiser_training": False,
        "callable": {
            "module": expected.__module__,
            "qualname": expected.__qualname__,
            "partial": True,
            "bound_args": [],
            "bound_kwargs": {},
        },
    }


def validate_element_mask_evidence(
    value: Any,
    candidate_definition: dict[str, Any],
    *,
    expected_training_config_sha256: str,
) -> None:
    """Validate the policy receipt before publishing or merging a shard."""

    policy = candidate_definition.get("element_mask_policy")
    if not isinstance(policy, dict):
        raise ValueError("candidate has no element-mask declaration")
    expected_keys = {
        "schema",
        "candidate_declaration",
        "training_config_sha256",
        "generation_model_config_sha256",
        "generation_override_applied",
        "verified_applied",
        "runtime_phase",
        "model_training",
        "denoiser_training",
        "callable",
    }
    if not isinstance(value, dict) or set(value) != expected_keys:
        raise ValueError(
            "element-mask evidence has an ambiguous field set"
        )
    if (
        value.get("schema") != ELEMENT_MASK_EVIDENCE_SCHEMA
        or value.get("candidate_declaration") != policy
        or value.get("verified_applied") is not True
        or value.get("runtime_phase") != "sampling"
        or value.get("model_training") is not False
        or value.get("denoiser_training") is not False
    ):
        raise ValueError("element-mask evidence violates its declaration")
    for field in (
        "training_config_sha256",
        "generation_model_config_sha256",
    ):
        digest = value.get(field)
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(
                character not in "0123456789abcdef"
                for character in digest
            )
        ):
            raise ValueError(f"element-mask evidence has invalid {field}")
    if value["training_config_sha256"] != expected_training_config_sha256:
        raise ValueError(
            "element-mask evidence is not bound to the training config"
        )
    expected_override = (
        policy["training_config"] != policy["generation_config"]
    )
    if value.get("generation_override_applied") is not expected_override:
        raise ValueError("element-mask override accounting is invalid")
    if (
        expected_override
        and value["generation_model_config_sha256"]
        == value["training_config_sha256"]
    ):
        raise ValueError(
            "element-mask generation override changed no config"
        )
    if (
        not expected_override
        and "orbdiff_wn" not in candidate_definition
        and value["generation_model_config_sha256"]
        != value["training_config_sha256"]
    ):
        raise ValueError(
            "unchanged element-mask policy changed the config"
        )
    if (
        "orbdiff_wn" in candidate_definition
        and value["generation_model_config_sha256"]
        == value["training_config_sha256"]
    ):
        raise ValueError("OrbDiff training-only target was not removed")

    target = policy["generation_config"]["_target_"]
    module, qualname = str(target).rsplit(".", 1)
    expected_callable = {
        "module": module,
        "qualname": qualname,
        "partial": True,
        "bound_args": [],
        "bound_kwargs": {},
    }
    if value.get("callable") != expected_callable:
        raise ValueError(
            "element-mask runtime callable disagrees with its declaration"
        )


def validate_orbdiff_generation_evidence(
    value: Any,
    candidate_definition: dict[str, Any],
    *,
    expected_training_config_sha256: str,
    sampling_evidence: dict[str, Any] | None = None,
) -> None:
    """Require a training-only target and the unmodified official sampler."""

    declaration = candidate_definition.get("orbdiff_wn")
    if declaration is None:
        if value is not None:
            raise ValueError("non-OrbDiff candidate has OrbDiff evidence")
        return
    expected_keys = {
        "schema",
        "candidate_declaration",
        "training_only_target_replacement",
        "training_lightning_target",
        "training_loss_target",
        "generation_lightning_target",
        "generation_loss_target",
        "official_field_weights",
        "custom_sampler_installed",
        "custom_generation_state_installed",
        "strict_checkpoint_restore",
        "training_config_sha256",
        "generation_model_config_sha256",
    }
    if not isinstance(value, dict) or set(value) != expected_keys:
        raise ValueError("OrbDiff generation evidence has ambiguous fields")
    expected = {
        "schema": ORBDIFF_GENERATION_EVIDENCE_SCHEMA,
        "candidate_declaration": declaration,
        "training_only_target_replacement": True,
        "training_lightning_target": (
            "crystalgen_l3.orbdiff_wn.OrbDiffKeyedLightningModule"
        ),
        "training_loss_target": (
            "crystalgen_l3.orbdiff_wn.OrbDiffWNMaterialsLoss"
        ),
        "generation_lightning_target": (
            "mattergen.diffusion.lightning_module."
            "DiffusionLightningModule"
        ),
        "generation_loss_target": "mattergen.common.loss.MaterialsLoss",
        "official_field_weights": {
            "cell": 1.0,
            "pos": 0.1,
            "atomic_numbers": 1.0,
        },
        "custom_sampler_installed": False,
        "custom_generation_state_installed": False,
        "strict_checkpoint_restore": True,
    }
    for key, expected_value in expected.items():
        if value.get(key) != expected_value:
            raise ValueError(f"OrbDiff generation evidence changed {key}")
    if (
        value.get("training_config_sha256")
        != expected_training_config_sha256
        or value.get("generation_model_config_sha256")
        == expected_training_config_sha256
    ):
        raise ValueError("OrbDiff generation config binding failed")
    for field in (
        "training_config_sha256",
        "generation_model_config_sha256",
    ):
        digest = value.get(field)
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError(f"OrbDiff evidence has invalid {field}")
    if sampling_evidence is not None:
        if (
            sampling_evidence.get("steps") != SAMPLING_STEPS
            or sampling_evidence.get("guidance_scale") != 0.0
            or "orb" in json.dumps(
                sampling_evidence, sort_keys=True
            ).lower()
        ):
            raise ValueError("OrbDiff changed the generation sampler")


def _validate_receipt_overlay_source(
    receipt: dict[str, Any],
    observed_seal: dict[str, Any],
) -> dict[str, Any]:
    """Bind v3 receipts to code while identifying historical receipt classes."""
    schema = receipt.get("schema")
    if schema == LEGACY_RECEIPT_SCHEMA:
        if (
            "source_overlay_sealed" in receipt
            or "source_overlay_seal" in receipt
        ):
            raise ValueError(
                "legacy research receipt has ambiguous overlay-seal fields"
            )
        return {
            "source_overlay_sealed": False,
            "source_overlay_schema": None,
            "source_overlay_tree_sha256": None,
            "generation_overlay_tree_sha256": observed_seal[
                "tree_sha256"
            ],
            "unsealed_reason": "legacy_v1_training_receipt",
        }
    if schema == PREPROCESSING_INELIGIBLE_RECEIPT_SCHEMA:
        raise ValueError(
            "v2 research receipt is preprocessing-ineligible; "
            "rerun from random initialization with the raw MP-20 cache"
        )
    if schema != RECEIPT_SCHEMA:
        raise ValueError("research receipt has an unknown schema")
    if receipt.get("source_overlay_sealed") is not True:
        raise ValueError("v3 research receipt is not source-overlay sealed")
    sealed = receipt.get("source_overlay_seal")
    if not isinstance(sealed, dict):
        raise ValueError("v3 research receipt has no overlay source seal")
    if sealed.get("schema") != OVERLAY_SOURCE_SCHEMA:
        raise ValueError("research receipt has the wrong overlay source schema")
    if sealed != observed_seal:
        raise ValueError("L3 overlay source changed after training")
    return {
        "source_overlay_sealed": True,
        "source_overlay_schema": OVERLAY_SOURCE_SCHEMA,
        "source_overlay_tree_sha256": observed_seal["tree_sha256"],
        "generation_overlay_tree_sha256": observed_seal["tree_sha256"],
        "unsealed_reason": None,
    }


def _validate_mirage_position_sde(
    position_corruption: Any, receipt_schema: str
) -> None:
    """Keep legacy health generation exact without weakening sealed runs."""
    if receipt_schema == LEGACY_RECEIPT_SCHEMA:
        if (
            str(position_corruption._target_)
            != (
                "mattergen.common.diffusion.corruption."
                "NumAtomsVarianceAdjustedWrappedVESDE"
            )
            or str(position_corruption.limit_info_key) != "num_atoms"
        ):
            raise ValueError(
                "legacy mirage position SDE is not its original "
                "slot-count recipe"
            )
        return
    if (
        str(position_corruption._target_)
        != (
            "crystalgen_l3.mirage."
            "ConfigurableNumAtomsVarianceAdjustedWrappedVESDE"
        )
        or str(position_corruption.variance_info_key)
        != "lattice_num_atoms"
        or str(position_corruption.batch_index_info_key) != "num_atoms"
    ):
        raise ValueError(
            "sealed mirage position SDE does not separate physical "
            "variance from tensor-slot indexing"
        )


def _validate_candidate_config(
    *,
    config: Any,
    receipt_schema: str,
    candidate_name: str,
    candidate_definition: dict[str, Any],
    cache: Path,
    runtime_root: Path,
    training_seed: int | None = None,
) -> str:
    family = candidate_definition.get("family")
    if family not in {
        "mattergen_control",
        "mattergen_fixedn_periodic",
        "mattergen_fixedn_periodic_hierhead",
        "mirage",
        "quotient_torus_flow",
        "quotient_torus_metric27",
        "mirage_quotient_torus_flow",
    }:
        raise ValueError(
            "generation supports only registered MatterGen fixed-N, mirage, "
            "quotient-torus, or combined candidates"
        )
    if list(config.data_module.properties) != []:
        raise ValueError("candidate config is not structure-only")
    if bool(config.auto_resume) or config.checkpoint_path is not None:
        raise ValueError("candidate config is not a fresh non-resumed run")
    if bool(getattr(config.lightning_module.diffusion_module, "load_original", False)):
        raise ValueError("candidate config enables original-weight loading")
    expected_scale = (
        runtime_root
        / "mattergen"
        / "common"
        / "gemnet"
        / "gemnet-dT.json"
    ).resolve()
    configured_scale = Path(
        str(
            config.lightning_module.diffusion_module.model.gemnet.scale_file
        )
    ).resolve()
    if configured_scale != expected_scale:
        raise ValueError("candidate config does not use its sanitized scales")
    configured_cache = Path(str(config.data_module.root_dir)).resolve()
    if configured_cache != cache:
        raise ValueError("receipt data cache disagrees with config.yaml")

    diffusion = config.lightning_module.diffusion_module
    expected_names = {
        "mattergen_control": {"l2_control"},
        "mattergen_fixedn_periodic": {
            "mattergen_fixedN_periodic2",
            "mattergen_fixedN_periodic2_basis24",
            "mattergen_fixedN_periodic2_globalmix",
            "mattergen_fixedN_periodic2_globalmix_localpair",
            "mattergen_fixedN_periodic2_globalmix_localpair_ema999",
            "mattergen_fixedN_periodic2_globalmix_late",
            "mattergen_fixedN_periodic2_globalmix_early_late",
            "mattergen_fixedN_periodic2_globalmix_phase_chem_residual",
            "mattergen_fixedN_periodic2_globalmix_phase_chem_moe",
            "mattergen_fixedN_periodic2_basis24_globalmix",
            "mattergen_fixedN_periodic2_orbdiff_k1",
            "mattergen_fixedN_periodic2_globalmix_orbdiff_k1",
            "mattergen_fixedN_periodic2_orbdiff_wn_k16",
            "mattergen_fixedN_periodic2_globalmix_orbdiff_wn_k16",
        },
        "mattergen_fixedn_periodic_hierhead": {
            "mattergen_fixedN_periodic2_hierhead",
            "mattergen_fixedN_periodic2_winner_soup",
        },
        "mirage": {
            "mirage_m20",
            "mirage_m20_null025",
            "mirage_m20_periodic",
            "mirage_periodic_local4",
        },
        "quotient_torus_flow": {
            "quotient_torus_flow",
            "quotient_torus_flow_pos1",
        },
        "quotient_torus_metric27": {
            "quotient_torus_metric27",
        },
        "mirage_quotient_torus_flow": {
            "mirage_torus_m20",
            "mirage_torus_m20_periodic",
        },
    }
    if candidate_name not in expected_names[str(family)]:
        raise ValueError(f"receipt has an unknown {family} candidate")

    from crystalgen_l3.train_candidate import (
        require_basis24_globalmix_config,
        require_candidate_element_mask_config,
        require_candidate_slot_config,
        require_orbdiff_config,
        require_terminal_ema_config,
    )

    require_candidate_element_mask_config(
        config, candidate_definition, phase="training"
    )
    require_candidate_slot_config(config, candidate_definition)
    require_basis24_globalmix_config(
        config,
        candidate_definition,
        training_seed=training_seed,
    )
    require_orbdiff_config(
        config,
        candidate_definition,
        training_seed=int(training_seed),
    )
    require_terminal_ema_config(config, candidate_definition)

    if str(family) in {
        "mattergen_fixedn_periodic",
        "mattergen_fixedn_periodic_hierhead",
    }:
        atom_corruption = diffusion.corruption.discrete_corruptions[
            "atomic_numbers"
        ]
        atom_embedding = diffusion.model.gemnet.atom_embedding
        expected_denoiser = (
            "crystalgen_l3.mirage."
            "MatterGenPeriodicHierarchicalDenoiser"
            if str(family) == "mattergen_fixedn_periodic_hierhead"
            else "mattergen.denoiser.GemNetTDenoiser"
        )
        if "winner_soup" in candidate_definition:
            expected_diffusion_target = (
                "crystalgen_l3.winner_soup."
                "WinnerSoupDiffusionModule"
            )
        elif "local_pair_aux" in candidate_definition:
            expected_diffusion_target = (
                "crystalgen_l3.local_pair_aux."
                "LocalPairAuxDiffusionModule"
            )
        elif "phase_chem_moe" in candidate_definition:
            expected_diffusion_target = (
                "crystalgen_l3.phase_chem_moe."
                "PhaseChemMoEDiffusionModule"
            )
        else:
            expected_diffusion_target = (
                "mattergen.diffusion.diffusion_module.DiffusionModule"
            )
        if (
            str(diffusion._target_) != expected_diffusion_target
            or str(diffusion.model._target_) != expected_denoiser
            or str(atom_embedding._target_)
            != (
                "crystalgen_l3.mirage."
                "MatterGenPeriodicAtomEmbedding"
            )
            or bool(atom_embedding.with_mask_type) is not True
            or bool(atom_embedding.periodic_features)
            is not bool(candidate_definition["periodic_features"])
        ):
            raise ValueError(
                "fixed-N periodic checkpoint has the wrong model identity"
            )
        if str(family) == "mattergen_fixedn_periodic_hierhead":
            from crystalgen_l3.mirage import (
                hierarchical_element_static_identity,
            )

            identity = hierarchical_element_static_identity()
            declared = candidate_definition.get("hierarchical_head")
            expected_declaration = {
                key: identity[key]
                for key in (
                    "head_schema",
                    "mapping_schema",
                    "mapping_sha256",
                    "group_channels",
                    "period_channels",
                    "group_rule",
                    "period_rule",
                    "combination_rule",
                    "structured_scale",
                    "structured_terminal_initialization",
                    "mapping_source",
                )
            }
            expected_declaration["input_hidden_dim"] = 512
            if declared != expected_declaration:
                raise ValueError(
                    "hierarchical head candidate definition changed"
                )
            if int(diffusion.model.hidden_dim) != int(
                declared["input_hidden_dim"]
            ):
                raise ValueError(
                    "hierarchical head changed MatterGen hidden_dim"
                )
            configured_identity = {
                "head_schema": str(
                    diffusion.model.hierarchical_head_schema
                ),
                "mapping_schema": str(
                    diffusion.model.hierarchical_mapping_schema
                ),
                "mapping_sha256": str(
                    diffusion.model.hierarchical_mapping_sha256
                ),
                "group_rule": str(
                    diffusion.model.hierarchical_group_rule
                ),
                "period_rule": str(
                    diffusion.model.hierarchical_period_rule
                ),
                "combination_rule": str(
                    diffusion.model.hierarchical_combination_rule
                ),
                "structured_scale": float(
                    diffusion.model.hierarchical_structured_scale
                ),
                "structured_terminal_initialization": str(
                    diffusion.model.hierarchical_zero_initialization
                ),
            }
            if configured_identity != {
                key: identity[key] for key in configured_identity
            }:
                raise ValueError(
                    "hierarchical head config identity changed"
                )
        if (
            str(atom_corruption._target_)
            != (
                "mattergen.diffusion.corruption.d3pm_corruption."
                "D3PMCorruption"
            )
            or int(atom_corruption.offset) != 1
            or str(atom_corruption.d3pm._target_)
            != "mattergen.diffusion.d3pm.d3pm.MaskDiffusion"
            or int(atom_corruption.d3pm.dim) != 101
        ):
            raise ValueError(
                "fixed-N periodic atom corruption changed MatterGen indexing"
            )
        if (
            str(diffusion.corruption.sdes["pos"]._target_)
            != (
                "mattergen.common.diffusion.corruption."
                "NumAtomsVarianceAdjustedWrappedVESDE"
            )
            or str(
                diffusion.corruption.sdes["pos"].limit_info_key
            )
            != "num_atoms"
            or str(diffusion.corruption.sdes["cell"]._target_)
            != (
                "mattergen.common.diffusion.corruption."
                "LatticeVPSDE.from_vpsde_config"
            )
            or {
                str(key): float(value)
                for key, value in diffusion.loss_fn.weights.items()
            }
            != {"cell": 1.0, "pos": 0.1, "atomic_numbers": 1.0}
        ):
            raise ValueError(
                "fixed-N periodic checkpoint changed atom/cell/field weights"
            )
        expected_loss_target = (
            "crystalgen_l3.orbdiff_wn.OrbDiffWNMaterialsLoss"
            if "orbdiff_wn" in candidate_definition
            else "mattergen.common.loss.MaterialsLoss"
        )
        if str(diffusion.loss_fn._target_) != expected_loss_target:
            raise ValueError("fixed-N periodic position objective changed")
        if any(
            str(transform.get("_target_", ""))
            in {
                "crystalgen_l3.mirage.PadMirageAtoms",
                "crystalgen_l3.mirage.PadLocalMirageAtoms",
            }
            for transform in config.data_module.transforms
        ):
            raise ValueError(
                "fixed-N periodic checkpoint unexpectedly pads atom slots"
            )

    if _uses_mirage(str(family)):
        if (
            str(diffusion.model._target_)
            != "crystalgen_l3.mirage.MirageGemNetTDenoiser"
        ):
            raise ValueError("mirage checkpoint config has the wrong denoiser")
        if int(
            diffusion.corruption.discrete_corruptions[
                "atomic_numbers"
            ].d3pm.dim
        ) != 102:
            raise ValueError("mirage checkpoint does not have 102 atom states")
        if (
            int(
                diffusion.corruption.discrete_corruptions[
                    "atomic_numbers"
                ].offset
            )
            != 0
        ):
            raise ValueError("mirage atom corruption does not preserve NULL=0")
        if (
            str(diffusion.corruption.sdes["cell"]._target_)
            != (
                "crystalgen_l3.mirage.ConfigurableLatticeVPSDE."
                "from_vpsde_config"
            )
            or str(diffusion.corruption.sdes["cell"].limit_info_key)
            != "lattice_num_atoms"
        ):
            raise ValueError("mirage lattice prior does not use the physical hint")
        if str(family) == "mirage":
            _validate_mirage_position_sde(
                diffusion.corruption.sdes["pos"], receipt_schema
            )
        if (
            str(diffusion.model.gemnet.atom_embedding._target_)
            != "crystalgen_l3.mirage.MirageAtomEmbedding"
            or bool(
                diffusion.model.gemnet.atom_embedding.periodic_features
            )
            is not bool(candidate_definition["periodic_features"])
        ):
            raise ValueError("mirage atom embedding disagrees with its definition")
        if (
            str(diffusion.model.element_mask_func._target_)
            != "crystalgen_l3.mirage.mask_mirage_logits"
            or diffusion.model.element_mask_func.get("_partial_") is not True
        ):
            raise ValueError("mirage atom-logit mask is not installed")
        fixed_pad_transforms = [
            transform
            for transform in config.data_module.transforms
            if str(transform.get("_target_", ""))
            == "crystalgen_l3.mirage.PadMirageAtoms"
        ]
        local_pad_transforms = [
            transform
            for transform in config.data_module.transforms
            if str(transform.get("_target_", ""))
            == "crystalgen_l3.mirage.PadLocalMirageAtoms"
        ]
        if _uses_local_mirage(candidate_definition):
            if (
                fixed_pad_transforms
                or len(local_pad_transforms) != 1
                or int(local_pad_transforms[0].max_slots)
                != int(candidate_definition["max_slots"])
                or int(local_pad_transforms[0].slack)
                != int(candidate_definition["slack"])
                or int(local_pad_transforms[0].hint_delta_min)
                != int(candidate_definition["train_hint_delta"][0])
                or int(local_pad_transforms[0].hint_delta_max)
                != int(candidate_definition["train_hint_delta"][1])
                or candidate_definition.get("train_hint_distribution")
                != "discrete_uniform"
                or candidate_definition.get("sampling_hint_source")
                != "mp20_train_marginal"
            ):
                raise ValueError(
                    "local Mirage config changed its registered slot policy"
                )
        elif (
            local_pad_transforms
            or len(fixed_pad_transforms) != 1
            or int(fixed_pad_transforms[0].slot_count)
            != MIRAGE_SLOT_COUNT
        ):
            raise ValueError(
                "mirage config is not the fixed K=20 representation"
            )
        expected_loss = (
            "crystalgen_l3.torus_flow."
            "MirageQuotientTorusFlowMaterialsLoss"
            if _uses_torus_flow(str(family))
            else "crystalgen_l3.mirage.MirageMaterialsLoss"
        )
        if (
            str(diffusion.loss_fn._target_) != expected_loss
            or float(diffusion.loss_fn.null_type_weight)
            != float(candidate_definition["null_type_weight"])
        ):
            raise ValueError("mirage loss disagrees with its candidate definition")

    if _uses_torus_flow(str(family)):
        expected_position_corruption = (
            "LatticeMetric27TorusFlowCorruption"
            if str(family) == "quotient_torus_metric27"
            else "QuotientTorusFlowCorruption"
        )
        if (
            str(diffusion._target_)
            != (
                "crystalgen_l3.torus_flow."
                "QuotientTorusFlowDiffusionModule"
            )
            or str(diffusion.corruption.sdes["pos"]._target_)
            != (
                "crystalgen_l3.torus_flow."
                f"{expected_position_corruption}"
            )
        ):
            raise ValueError("quotient-torus checkpoint config is inconsistent")
        expected_loss = (
            "crystalgen_l3.torus_flow."
            "MirageQuotientTorusFlowMaterialsLoss"
            if _uses_mirage(str(family))
            else (
                "crystalgen_l3.torus_flow."
                "QuotientTorusFlowMaterialsLoss"
            )
        )
        if (
            str(diffusion.loss_fn._target_) != expected_loss
            or float(diffusion.loss_fn.weights.pos)
            != float(candidate_definition["pos_weight"])
        ):
            raise ValueError(
                "quotient-torus loss disagrees with its candidate definition"
            )
    return str(family)


def require_exact_l2_preprocessing_receipt(
    receipt: dict[str, Any],
    observed_evidence: dict[str, Any],
) -> None:
    if receipt.get("preprocessing_evidence") != observed_evidence:
        raise ValueError(
            "research receipt does not prove exact L2 preprocessing parity"
        )


def _load_and_validate_bundle(
    run_dir: Path,
    mattergen_root: Path,
    runtime_root: Path,
    source_evidence: dict[str, Any],
    overlay_source_seal: dict[str, Any],
    expected_candidate: str | None,
) -> tuple[dict[str, Any], Any, Path, Path, str, dict[str, Any]]:
    from omegaconf import OmegaConf

    from crystalgen_l3.train_candidate import (
        CANDIDATES,
        EXPECTED_MATTERGEN_COMMIT,
        _require_from_scratch_config,
        candidate_uses_basis24,
        candidate_uses_globalmix,
        candidate_uses_local_pair,
        candidate_uses_staged_globalmix,
        candidate_uses_phase_chem_moe,
        candidate_uses_winner_soup,
        candidate_uses_orbdiff,
        candidate_uses_terminal_ema,
        verify_exact_l2_preprocessing,
    )

    if _git_head(mattergen_root) != EXPECTED_MATTERGEN_COMMIT:
        raise RuntimeError("MatterGen source is not the task-pinned commit")

    receipt_path = run_dir / "research_receipt.json"
    config_path = run_dir / "config.yaml"
    checkpoint_path = run_dir / "checkpoints" / "last.ckpt"
    receipt = _load_json_object(receipt_path, "research receipt")
    _require_regular_file(config_path, "candidate config")
    _require_regular_file(checkpoint_path, "terminal checkpoint")

    overlay_status = _validate_receipt_overlay_source(
        receipt, overlay_source_seal
    )
    fixed_invariants = {
        "mattergen_commit": EXPECTED_MATTERGEN_COMMIT,
        "random_initialization": True,
        "pretrained_weights_used": False,
        "initial_checkpoint": None,
        "resume_used": False,
        "benchmark_oracle_used_for_training": False,
        "training_data": "task_mp20_train_only",
        "external_training_data_used": False,
        "external_gemnet_scales_used": False,
        "gemnet_scale_policy": "fresh_unfitted_unit_scales",
        "gemnet_scale_source_sha256": EMPTY_GEMNET_SCALE_SHA256,
        "gemnet_scale_count": 22,
        "gemnet_automatic_fit_enabled": False,
        "validation_dataset_instantiated": False,
        "validation_batches": 0,
        "checkpoint_policy": "last_globally_synchronized_step",
    }
    for field, expected in fixed_invariants.items():
        if receipt.get(field) != expected:
            raise ValueError(f"research receipt has invalid {field}")
    if (
        receipt.get("runtime_source_tree_sha256")
        != source_evidence["runtime_source_tree_sha256"]
    ):
        raise ValueError("sanitized runtime source tree changed after training")

    candidate_name = receipt.get("candidate")
    if not isinstance(candidate_name, str) or candidate_name not in CANDIDATES:
        raise ValueError("research receipt has an unknown candidate")
    if expected_candidate is not None and candidate_name != expected_candidate:
        raise ValueError(
            f"expected candidate {expected_candidate}, got {candidate_name}"
        )
    expected_definition = CANDIDATES[candidate_name]
    if receipt.get("candidate_definition") != expected_definition:
        raise ValueError("candidate definition disagrees with train_candidate.py")
    if (
        candidate_uses_phase_chem_moe(expected_definition)
        or candidate_uses_winner_soup(expected_definition)
    ):
        phase_run_policy = {
            "run_class": "formal_probe",
            "non_promotable": False,
            "promotion_eligible": True,
            "generation_authorized": True,
            "mlff_authorized": False,
            "sun_authorized": False,
        }
        for field, expected in phase_run_policy.items():
            if receipt.get(field) != expected:
                raise ValueError(
                    "Phase/Chem MoE generation rejects run policy field "
                    f"{field}"
                )
    training_seed = receipt.get("seed")
    if type(training_seed) is not int or not 0 <= training_seed < 2**63 - 1:
        raise ValueError("research receipt has an invalid training seed")

    for field, path in (
        ("config_sha256", config_path),
        ("checkpoint_sha256", checkpoint_path),
    ):
        digest = receipt.get(field)
        if not isinstance(digest, str) or digest.lower() != _sha256(path):
            raise ValueError(f"research bundle does not match {field}")

    try:
        cache = Path(receipt["data_cache"]).resolve()
    except (KeyError, TypeError) as exc:
        raise ValueError("research receipt has no valid data_cache") from exc
    config = OmegaConf.load(config_path)
    _require_from_scratch_config(config, runtime_root)
    canonical_hash = _config_hash(config, OmegaConf)
    if receipt.get("candidate_config_sha256") != canonical_hash:
        raise ValueError("candidate config hash disagrees with the receipt")
    family = _validate_candidate_config(
        config=config,
        receipt_schema=str(receipt["schema"]),
        candidate_name=candidate_name,
        candidate_definition=expected_definition,
        cache=cache,
        runtime_root=runtime_root,
        training_seed=training_seed,
    )
    preprocessing_evidence = verify_exact_l2_preprocessing(
        config,
        cache=cache,
        candidate_definition=expected_definition,
        training_seed=training_seed,
    )
    require_exact_l2_preprocessing_receipt(
        receipt, preprocessing_evidence
    )
    if candidate_uses_basis24(expected_definition):
        from crystalgen_l3.basis_globalmix import (
            validate_basis24_rng_evidence,
        )

        devices = receipt.get("devices")
        if type(devices) is not int or devices <= 0:
            raise ValueError(
                "Basis-24 receipt has invalid device accounting"
            )
        validate_basis24_rng_evidence(
            receipt.get("basis24_rng_evidence"),
            expected_train_seed=training_seed,
            expected_world_size=devices,
        )
    elif "basis24_rng_evidence" in receipt:
        raise ValueError(
            "non-Basis-24 candidate fabricated augmentation RNG evidence"
        )
    if candidate_uses_globalmix(expected_definition):
        from crystalgen_l3.basis_globalmix import (
            validate_globalmix_initialization_evidence,
        )

        devices = receipt.get("devices")
        if type(devices) is not int or devices <= 0:
            raise ValueError(
                "GlobalMix receipt has invalid device accounting"
            )
        validate_globalmix_initialization_evidence(
            receipt.get("globalmix_initialization_evidence"),
            expected_train_seed=training_seed,
            expected_world_size=devices,
        )
    elif "globalmix_initialization_evidence" in receipt:
        raise ValueError(
            "non-GlobalMix candidate fabricated initialization evidence"
        )
    if candidate_uses_local_pair(expected_definition):
        from crystalgen_l3.local_pair_aux import (
            validate_local_pair_initialization_evidence,
        )

        devices = receipt.get("devices")
        if type(devices) is not int or devices <= 0:
            raise ValueError(
                "local-pair receipt has invalid device accounting"
            )
        validate_local_pair_initialization_evidence(
            receipt.get("local_pair_initialization_evidence"),
            expected_train_seed=training_seed,
            expected_world_size=devices,
        )
    elif "local_pair_initialization_evidence" in receipt:
        raise ValueError(
            "non-local-pair candidate fabricated initialization evidence"
        )
    if candidate_uses_staged_globalmix(expected_definition):
        from crystalgen_l3.staged_globalmix import (
            validate_staged_globalmix_initialization_evidence,
        )

        devices = receipt.get("devices")
        if type(devices) is not int or devices <= 0:
            raise ValueError(
                "staged GlobalMix receipt has invalid device accounting"
            )
        validate_staged_globalmix_initialization_evidence(
            receipt.get("staged_globalmix_initialization_evidence"),
            expected_train_seed=training_seed,
            expected_world_size=devices,
            expected_block_indices=expected_definition[
                "staged_globalmix"
            ]["block_indices"],
        )
    elif "staged_globalmix_initialization_evidence" in receipt:
        raise ValueError(
            "non-staged-GlobalMix candidate fabricated initialization evidence"
        )
    if candidate_uses_phase_chem_moe(expected_definition):
        from crystalgen_l3.phase_chem_moe import (
            validate_phase_chem_moe_initialization_evidence,
        )

        devices = receipt.get("devices")
        if type(devices) is not int or devices <= 0:
            raise ValueError(
                "Phase/Chem MoE receipt has invalid device accounting"
            )
        validate_phase_chem_moe_initialization_evidence(
            receipt.get("phase_chem_moe_initialization_evidence"),
            expected_train_seed=training_seed,
            expected_world_size=devices,
        )
    elif "phase_chem_moe_initialization_evidence" in receipt:
        raise ValueError(
            "non-Phase/Chem MoE candidate fabricated initialization evidence"
        )
    if candidate_uses_winner_soup(expected_definition):
        from crystalgen_l3.winner_soup import (
            validate_winner_soup_initialization_evidence,
        )

        devices = receipt.get("devices")
        if type(devices) is not int or devices <= 0:
            raise ValueError(
                "winner-soup receipt has invalid device accounting"
            )
        validate_winner_soup_initialization_evidence(
            receipt.get("winner_soup_initialization_evidence"),
            expected_train_seed=training_seed,
            expected_world_size=devices,
        )
    elif "winner_soup_initialization_evidence" in receipt:
        raise ValueError(
            "non-winner-soup candidate fabricated initialization evidence"
        )
    if candidate_uses_orbdiff(expected_definition):
        from crystalgen_l3.orbdiff_wn import (
            validate_orbdiff_training_evidence,
        )

        devices = receipt.get("devices")
        if type(devices) is not int or devices <= 0:
            raise ValueError("OrbDiff receipt has invalid device accounting")
        validate_orbdiff_training_evidence(
            receipt.get("orbdiff_training_evidence"),
            expected_train_seed=training_seed,
            expected_world_size=devices,
            declaration=expected_definition["orbdiff_wn"],
        )
    elif "orbdiff_training_evidence" in receipt:
        raise ValueError(
            "non-OrbDiff candidate fabricated target RNG evidence"
        )
    if candidate_uses_terminal_ema(expected_definition):
        from crystalgen_l3.terminal_ema import (
            validate_terminal_ema_evidence,
        )

        devices = receipt.get("devices")
        if type(devices) is not int or devices <= 0:
            raise ValueError(
                "terminal EMA receipt has invalid device accounting"
            )
        validate_terminal_ema_evidence(
            receipt.get("terminal_ema_evidence"),
            expected_global_step=receipt.get("global_step"),
            expected_world_size=devices,
        )
    elif "terminal_ema_evidence" in receipt:
        raise ValueError(
            "non-EMA candidate fabricated terminal EMA evidence"
        )
    if family == "mattergen_fixedn_periodic_hierhead":
        from crystalgen_l3.mirage import (
            validate_hierarchical_head_training_evidence,
        )

        devices = receipt.get("devices")
        if type(devices) is not int or devices <= 0:
            raise ValueError(
                "hierarchical head receipt has invalid device accounting"
            )
        validate_hierarchical_head_training_evidence(
            receipt.get("hierarchical_head_evidence"),
            hidden_dim=int(config.lightning_module.diffusion_module.model.hidden_dim),
            expect_distributed=devices > 1,
        )
    elif "hierarchical_head_evidence" in receipt:
        raise ValueError(
            "non-hierarchical candidate fabricated hierarchical evidence"
        )

    for field in ("global_step", "total_parameters", "trainable_parameters"):
        value = receipt.get(field)
        if type(value) is not int or value < 0:
            raise ValueError(f"research receipt has invalid {field}")
    if receipt["total_parameters"] <= 0 or receipt["trainable_parameters"] <= 0:
        raise ValueError("research receipt has an empty model")
    elapsed = receipt.get("elapsed_sec")
    wall_limit = receipt.get("train_wall_limit_sec")
    if (
        isinstance(elapsed, bool)
        or not isinstance(elapsed, (int, float))
        or not math.isfinite(float(elapsed))
        or float(elapsed) < 0.0
        or type(wall_limit) is not int
        or not 1 <= wall_limit <= MAX_TRAIN_SECONDS
        or float(elapsed) > wall_limit
    ):
        raise ValueError("research receipt has an invalid training wall")
    return receipt, config, checkpoint_path, cache, family, overlay_status


def _torch_load(path: Path, torch_module: Any) -> dict[str, Any]:
    try:
        payload = torch_module.load(
            str(path), map_location="cpu", weights_only=False
        )
    except TypeError:
        payload = torch_module.load(str(path), map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError("terminal checkpoint is not a Lightning checkpoint")
    return payload


def _restore_model(
    *,
    config: Any,
    checkpoint_path: Path,
    receipt: dict[str, Any],
    generation_config: Any | None = None,
) -> tuple[Any, Any]:
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    payload = _torch_load(checkpoint_path, torch)
    if "state_dict" not in payload or not isinstance(payload["state_dict"], dict):
        raise ValueError("terminal checkpoint has no state_dict")
    if "config" not in payload:
        raise ValueError("terminal checkpoint has no embedded config")
    embedded = OmegaConf.create(payload["config"])
    if _config_hash(embedded, OmegaConf) != _config_hash(config, OmegaConf):
        raise ValueError("terminal checkpoint config disagrees with config.yaml")
    if int(payload.get("global_step", -1)) != receipt["global_step"]:
        raise ValueError("terminal checkpoint global_step disagrees with receipt")

    model_source = config if generation_config is None else generation_config
    model = instantiate(model_source.lightning_module)
    incompatible = model.load_state_dict(payload["state_dict"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError("strict terminal checkpoint restore was incomplete")
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    if (
        total_parameters != receipt["total_parameters"]
        or trainable_parameters != receipt["trainable_parameters"]
    ):
        raise ValueError("restored model parameter inventory disagrees with receipt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    return model, device


def _derive_train_atom_count_prior(
    cache: Path,
) -> tuple[dict[int, float], dict[str, Any]]:
    import numpy as np

    counts_path = _require_regular_file(
        cache / "train" / "num_atoms.npy",
        "visible-train atom counts",
    )
    values = np.load(counts_path, allow_pickle=False)
    if values.ndim != 1 or values.size == 0 or values.dtype.kind not in "iu":
        raise ValueError("visible-train num_atoms.npy is not a 1D integer array")
    values = values.astype(np.int64, copy=False)
    if bool(np.any(values < 1)) or bool(np.any(values > MIRAGE_SLOT_COUNT)):
        raise ValueError("visible-train atom counts are outside MP-20")
    histogram = tuple(
        int(value)
        for value in np.bincount(
            values, minlength=MIRAGE_SLOT_COUNT + 1
        )[1 : MIRAGE_SLOT_COUNT + 1]
    )
    if (
        _sha256(counts_path) != MP20_NUM_ATOMS_SHA256
        or int(values.size) != MP20_ATOM_COUNT_TOTAL
        or histogram != MP20_ATOM_COUNT_HISTOGRAM
    ):
        raise ValueError(
            "visible-train atom counts differ from sealed MP-20 histogram"
        )
    distribution = {
        atom_count: (
            MP20_ATOM_COUNT_HISTOGRAM[atom_count - 1]
            / MP20_ATOM_COUNT_TOTAL
        )
        for atom_count in MP20_ATOM_COUNT_SUPPORT
    }
    if abs(sum(distribution.values()) - 1.0) > 1e-12:
        raise RuntimeError("derived train atom-count prior is not normalized")
    evidence = expected_train_atom_count_prior_evidence()
    validate_train_atom_count_prior_evidence(evidence)
    return distribution, evidence


def _compose_sampler(*, model: Any, mattergen_root: Path, family: str) -> tuple[Any, Any]:
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    overrides: list[str] = []
    if _uses_torus_flow(family):
        overrides = [
            (
                "sampler_partial.predictor_partials.pos._target_="
                "crystalgen_l3.torus_flow.QuotientTorusFlowPredictor"
            ),
            "~sampler_partial.corrector_partials.pos",
        ]
    with initialize_config_dir(
        version_base="1.1",
        config_dir=str(mattergen_root / "sampling_conf"),
    ):
        sampling_config = compose(
            config_name="default", overrides=overrides
        )
    if int(sampling_config.sampler_partial.N) != SAMPLING_STEPS:
        raise ValueError("sampling config does not use the fixed 1,000 steps")
    if float(sampling_config.sampler_partial.guidance_scale) != 0.0:
        raise ValueError("research generation must remain unconditional")
    if _uses_torus_flow(family):
        predictor_target = str(
            sampling_config.sampler_partial.predictor_partials.pos._target_
        )
        if predictor_target != (
            "crystalgen_l3.torus_flow.QuotientTorusFlowPredictor"
        ):
            raise ValueError("torus sampling did not install its predictor")
        if "pos" in sampling_config.sampler_partial.corrector_partials:
            raise ValueError("torus sampling must not attach a pos corrector")
    sampler_partial = instantiate(sampling_config.sampler_partial)
    sampler = sampler_partial(pl_module=model)
    sampling_evidence = {
        "config_sha256": _config_hash(sampling_config, OmegaConf),
        "steps": SAMPLING_STEPS,
        "pos_predictor": str(
            sampling_config.sampler_partial.predictor_partials.pos._target_
        ),
        "pos_corrector": (
            None
            if "pos" not in sampling_config.sampler_partial.corrector_partials
            else str(
                sampling_config.sampler_partial.corrector_partials.pos._target_
            )
        ),
        "guidance_scale": 0.0,
    }
    return sampler, sampling_evidence


def _seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _draw_hints(
    distribution: dict[int, float], n: int, seed: int
) -> Any:
    import numpy as np

    support = np.asarray(sorted(distribution), dtype=np.int64)
    probabilities = np.asarray(
        [distribution[int(value)] for value in support], dtype=np.float64
    )
    # The dedicated RNG makes the hint panel reproducible without coupling it
    # to torch's reverse-process draws.
    rng = np.random.RandomState(seed % (2**32))
    return rng.choice(support, size=n, p=probabilities).astype(
        np.int64, copy=False
    )


def _expected_tensor_slot_count(
    *,
    hint: int,
    family: str,
    candidate_definition: dict[str, Any],
) -> int:
    if _uses_local_mirage(candidate_definition):
        from crystalgen_l3.mirage import local_mirage_slot_count

        return local_mirage_slot_count(
            hint,
            max_slots=int(candidate_definition["max_slots"]),
            slack=int(candidate_definition["slack"]),
        )
    return MIRAGE_SLOT_COUNT if _uses_mirage(family) else int(hint)


def _make_condition_dataset(
    hints: Any,
    family: str,
    candidate_definition: dict[str, Any],
) -> Any:
    from mattergen.common.data.dataset import NumAtomsCrystalDataset

    transforms = None
    if _uses_mirage(family):
        if _uses_local_mirage(candidate_definition):
            from crystalgen_l3.mirage import (
                PrepareLocalMirageSamplingSlots,
            )

            transforms = [
                PrepareLocalMirageSamplingSlots(
                    max_slots=int(candidate_definition["max_slots"]),
                    slack=int(candidate_definition["slack"]),
                )
            ]
        else:
            from crystalgen_l3.mirage import PrepareMirageSamplingSlots

            transforms = [PrepareMirageSamplingSlots(MIRAGE_SLOT_COUNT)]
    return NumAtomsCrystalDataset(
        num_atoms=hints,
        structure_id=None,
        properties={},
        transforms=transforms,
    )


def _finite_tensor(tensor: Any, torch_module: Any) -> bool:
    return bool(torch_module.isfinite(tensor).all().item())


def _decode_graph(
    graph: Any,
    family: str,
    *,
    expected_slot_count: int | None = None,
) -> tuple[Any | None, str | None]:
    import torch
    from mattergen.common.utils.data_utils import (
        lattice_matrix_to_params_torch,
    )
    from mattergen.common.utils.eval_utils import make_structure
    from mattergen.common.utils.globals import SELECTED_ATOMIC_NUMBERS

    try:
        atomic_numbers = graph.atomic_numbers.detach().to("cpu").long()
        positions = graph.pos.detach().to("cpu").float()
        cell = graph.cell.detach().to("cpu").float()
    except Exception:
        return None, "malformed_model_output"
    if (
        atomic_numbers.ndim != 1
        or positions.ndim != 2
        or positions.shape != (atomic_numbers.numel(), 3)
        or cell.shape != (1, 3, 3)
    ):
        return None, "malformed_model_output"

    if _uses_mirage(family):
        expected_slots = (
            MIRAGE_SLOT_COUNT
            if expected_slot_count is None
            else int(expected_slot_count)
        )
        if atomic_numbers.numel() != expected_slots:
            return None, "wrong_mirage_slot_count"
        if bool((atomic_numbers == MASK_ATOM).any().item()):
            return None, "residual_mask"
        keep = atomic_numbers != NULL_ATOM
        if not bool(keep.any().item()):
            return None, "all_null"
        atomic_numbers = atomic_numbers[keep]
        positions = positions[keep]
    elif bool((atomic_numbers == MASK_ATOM).any().item()):
        return None, "residual_mask"

    allowed = torch.as_tensor(
        list(SELECTED_ATOMIC_NUMBERS), dtype=torch.long
    )
    if atomic_numbers.numel() == 0:
        return None, "empty_structure"
    if not bool(torch.isin(atomic_numbers, allowed).all().item()):
        return None, "invalid_atom_token"
    if not _finite_tensor(positions, torch) or not _finite_tensor(cell, torch):
        return None, "non_finite_model_output"
    try:
        lengths, angles = lattice_matrix_to_params_torch(cell)
        if not _finite_tensor(lengths, torch) or not _finite_tensor(angles, torch):
            return None, "non_finite_lattice"
        structure = make_structure(
            lengths=lengths[0],
            angles=angles[0],
            atom_types=atomic_numbers,
            frac_coords=positions,
        )
        # Exercise the exact serialization used by downstream raw diagnostics.
        json.dumps(structure.as_dict(), allow_nan=False)
    except Exception:
        return None, "structure_decode_error"
    return structure, None


def _request_record(
    *,
    index: int,
    seed: int,
    hint: int,
    family: str,
    status: str,
    failure: str | None,
    decoded_num_atoms: int | None,
    tensor_slot_count: int,
    detail: str | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "request_index": index,
        "request_id": f"seed-{seed}-request-{index:06d}",
        "structure_index": index,
        "status": status,
        "failure": failure,
        "lattice_num_atoms_hint": hint,
        "tensor_slot_count": int(tensor_slot_count),
        "decoded_num_atoms": decoded_num_atoms,
    }
    if detail:
        record["failure_detail"] = detail[:500]
    return record


def _write_json(path: Path, payload: Any, *, indent: int | None) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(
            payload,
            handle,
            indent=indent,
            sort_keys=indent is not None,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":") if indent is None else None,
        )
        handle.write("\n")
    os.replace(temporary, path)


def generate(args: argparse.Namespace) -> int:
    if not 1 <= args.n <= MAX_REQUESTS:
        raise ValueError(f"n must be in [1, {MAX_REQUESTS}]")
    if not 0 <= args.seed < 2**31:
        raise ValueError("seed must be in [0, 2**31)")
    if not 1 <= args.batch_size <= 256:
        raise ValueError("batch_size must be in [1, 256]")

    mattergen_root = Path(args.mattergen_root).resolve()
    run_dir = Path(args.run).resolve()
    out_dir = Path(args.out).resolve()
    if out_dir.exists():
        raise FileExistsError(f"refusing to reuse output directory: {out_dir}")
    runtime_root = run_dir / RUNTIME_SOURCE_DIRNAME
    source_evidence = verify_sanitized_runtime_source(runtime_root)
    overlay_source_seal = seal_overlay_source(OVERLAY_ROOT)
    _prepare_imports(runtime_root, mattergen_root)

    # Importing this module registers MatterGen's OmegaConf resolvers before
    # loading the sealed training config.
    from mattergen.common.utils import globals as _mattergen_globals  # noqa: F401

    receipt, config, checkpoint_path, cache, family, overlay_status = (
        _load_and_validate_bundle(
            run_dir=run_dir,
            mattergen_root=mattergen_root,
            runtime_root=runtime_root,
            source_evidence=source_evidence,
            overlay_source_seal=overlay_source_seal,
            expected_candidate=args.candidate,
        )
    )
    from crystalgen_l3.train_candidate import (
        _require_checkpoint_unit_scales,
        _require_runtime_import_identity,
        _require_unit_gemnet_scales,
        _verify_mp20_train_cache,
    )

    _require_runtime_import_identity(runtime_root)
    cache_evidence = _verify_mp20_train_cache(cache)
    if receipt.get("data_cache_evidence") != cache_evidence:
        raise ValueError(
            "current MP-20 train cache disagrees with the training receipt"
        )
    distribution, prior_evidence = _derive_train_atom_count_prior(cache)
    _seed_everything(args.seed)
    hints = _draw_hints(distribution, args.n, args.seed)
    candidate_definition = receipt["candidate_definition"]
    slot_counts = [
        _expected_tensor_slot_count(
            hint=int(hint),
            family=family,
            candidate_definition=candidate_definition,
        )
        for hint in hints
    ]
    dataset = _make_condition_dataset(
        hints, family, candidate_definition
    )
    (
        generation_config,
        element_mask_evidence,
        orbdiff_generation_evidence,
    ) = (
        _prepare_generation_model_config(
            config, receipt["candidate_definition"]
        )
    )
    model, device = _restore_model(
        config=config,
        checkpoint_path=checkpoint_path,
        receipt=receipt,
        generation_config=generation_config,
    )
    terminal_ema_selection_evidence = None
    from crystalgen_l3.train_candidate import candidate_uses_terminal_ema

    if candidate_uses_terminal_ema(candidate_definition):
        from crystalgen_l3.terminal_ema import (
            validate_checkpoint_selected_ema,
        )

        terminal_ema_selection_evidence = (
            validate_checkpoint_selected_ema(
                model,
                receipt.get("terminal_ema_evidence"),
                expected_global_step=int(receipt["global_step"]),
                expected_world_size=int(receipt["devices"]),
            )
        )
    if orbdiff_generation_evidence is not None:
        from mattergen.common.loss import MaterialsLoss
        from mattergen.diffusion.lightning_module import (
            DiffusionLightningModule,
        )

        if (
            type(model) is not DiffusionLightningModule
            or type(model.diffusion_module.loss_fn) is not MaterialsLoss
            or any(
                "orbdiff" in key.lower()
                for key in model.state_dict().keys()
            )
        ):
            raise RuntimeError(
                "OrbDiff training-only state leaked into generation"
            )
    hierarchical_head_evidence = None
    if family == "mattergen_fixedn_periodic_hierhead":
        from crystalgen_l3.mirage import (
            hierarchical_head_generation_evidence,
        )

        hierarchical_head_evidence = (
            hierarchical_head_generation_evidence(
                model=model,
                training_evidence=receipt.get(
                    "hierarchical_head_evidence"
                ),
                hidden_dim=int(
                    config.lightning_module.diffusion_module.model.hidden_dim
                ),
                expect_distributed_training=bool(
                    receipt["devices"] > 1
                ),
            )
        )
    winner_soup_evidence = None
    if "winner_soup" in receipt["candidate_definition"]:
        from crystalgen_l3.winner_soup import (
            winner_soup_static_identity,
        )

        winner_soup_evidence = winner_soup_static_identity(
            model.diffusion_module.model.gemnet
        )
    element_mask_evidence.update(
        _verify_runtime_element_mask(
            model, receipt["candidate_definition"]
        )
    )
    validate_element_mask_evidence(
        element_mask_evidence,
        receipt["candidate_definition"],
        expected_training_config_sha256=receipt[
            "candidate_config_sha256"
        ],
    )
    import torch

    checkpoint_scale_names = _require_checkpoint_unit_scales(
        checkpoint_path, torch
    )
    runtime_scale_names = _require_unit_gemnet_scales(model, torch)
    if (
        checkpoint_scale_names != runtime_scale_names
        or runtime_scale_names != receipt["gemnet_scale_parameter_names"]
    ):
        raise RuntimeError("GemNet scale provenance changed during restore")
    sampler, sampling_evidence = _compose_sampler(
        model=model, mattergen_root=mattergen_root, family=family
    )
    validate_orbdiff_generation_evidence(
        orbdiff_generation_evidence,
        receipt["candidate_definition"],
        expected_training_config_sha256=receipt[
            "candidate_config_sha256"
        ],
        sampling_evidence=sampling_evidence,
    )

    from mattergen.common.data.collate import collate

    out_dir.mkdir(parents=True, exist_ok=False)
    structures: list[dict[str, Any] | None] = [None] * args.n
    requests: list[dict[str, Any] | None] = [None] * args.n
    sampling_calls = 0
    trajectories_attempted = 0
    started = time.monotonic()

    for start in range(0, args.n, args.batch_size):
        stop = min(start + args.batch_size, args.n)
        batch_count = stop - start
        conditioning = collate([dataset[index] for index in range(start, stop)])
        sampling_calls += 1
        trajectories_attempted += batch_count
        try:
            _sample, mean = sampler.sample(conditioning, mask=None)
            outputs = mean.to_data_list()
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            for index in range(start, stop):
                requests[index] = _request_record(
                    index=index,
                    seed=args.seed,
                    hint=int(hints[index]),
                    family=family,
                    status="generation_failed",
                    failure="sampler_exception",
                    decoded_num_atoms=None,
                    tensor_slot_count=slot_counts[index],
                    detail=detail,
                )
            continue

        if len(outputs) != batch_count:
            detail = (
                f"sampler returned {len(outputs)} records for "
                f"{batch_count} direct requests"
            )
            # Discard the entire mismatched batch.  Selecting a subset of extra
            # outputs would itself be candidate-pool selection.
            for index in range(start, stop):
                requests[index] = _request_record(
                    index=index,
                    seed=args.seed,
                    hint=int(hints[index]),
                    family=family,
                    status="generation_failed",
                    failure="sampler_cardinality_mismatch",
                    decoded_num_atoms=None,
                    tensor_slot_count=slot_counts[index],
                    detail=detail,
                )
            continue

        for offset, graph in enumerate(outputs):
            index = start + offset
            structure, failure = _decode_graph(
                graph,
                family,
                expected_slot_count=slot_counts[index],
            )
            if structure is None:
                requests[index] = _request_record(
                    index=index,
                    seed=args.seed,
                    hint=int(hints[index]),
                    family=family,
                    status="invalid",
                    failure=failure,
                    decoded_num_atoms=None,
                    tensor_slot_count=slot_counts[index],
                )
                continue
            structure_payload = structure.as_dict()
            structures[index] = structure_payload
            requests[index] = _request_record(
                index=index,
                seed=args.seed,
                hint=int(hints[index]),
                family=family,
                status="generated",
                failure=None,
                decoded_num_atoms=len(structure),
                tensor_slot_count=slot_counts[index],
            )

    elapsed = time.monotonic() - started
    if any(record is None for record in requests):
        raise RuntimeError("internal error: a direct request has no manifest slot")
    request_records = [record for record in requests if record is not None]
    if len(request_records) != args.n or len(structures) != args.n:
        raise RuntimeError("internal error: output cardinality changed")
    if seal_overlay_source(OVERLAY_ROOT) != overlay_source_seal:
        raise RuntimeError("L3 overlay source changed during generation")

    structures_path = out_dir / "structures.json"
    _write_json(structures_path, structures, indent=None)
    status_counts: dict[str, int] = {}
    failure_counts: dict[str, int] = {}
    for record in request_records:
        status = str(record["status"])
        status_counts[status] = status_counts.get(status, 0) + 1
        failure = record["failure"]
        if failure is not None:
            failure = str(failure)
            failure_counts[failure] = failure_counts.get(failure, 0) + 1

    manifest = {
        "schema": OUTPUT_SCHEMA,
        "candidate": receipt["candidate"],
        "candidate_family": family,
        "seed": int(args.seed),
        "n_requested": int(args.n),
        "n_manifest_records": len(request_records),
        "structures_file": {
            "path": "structures.json",
            "sha256": _sha256(structures_path),
            "record_count": len(structures),
            "failure_placeholder": None,
        },
        "status_counts": status_counts,
        "failure_counts": failure_counts,
        "requests": request_records,
        "direct_sampling_contract": {
            "one_trajectory_per_request": True,
            "fixed_requested_denominator": True,
            "resampling": False,
            "backfill": False,
            "candidate_pool": False,
            "post_sampling_ranking": False,
            "sampling_calls": sampling_calls,
            "trajectories_attempted": trajectories_attempted,
        },
        "mirage_decode": (
            (
                {
                    "slot_policy": LOCAL_MIRAGE_SLOT_POLICY,
                    "max_slots": int(
                        candidate_definition["max_slots"]
                    ),
                    "slack": int(candidate_definition["slack"]),
                    "slot_formula": "min(max_slots,hint+slack)",
                    "atom_count_input_role": (
                        "lattice_num_atoms_hint_only"
                    ),
                    "null_atom": NULL_ATOM,
                    "mask_atom": MASK_ATOM,
                    "null_removal": (
                        "deterministic_preserve_slot_order"
                    ),
                    "all_null_policy": "invalid_placeholder",
                    "residual_mask_policy": "invalid_placeholder",
                    "wrong_slot_count_policy": "invalid_placeholder",
                }
                if _uses_local_mirage(candidate_definition)
                else {
                    "slot_count": MIRAGE_SLOT_COUNT,
                    "atom_count_input_role": (
                        "lattice_num_atoms_hint_only"
                    ),
                    "null_atom": NULL_ATOM,
                    "mask_atom": MASK_ATOM,
                    "null_removal": (
                        "deterministic_preserve_slot_order"
                    ),
                    "all_null_policy": "invalid_placeholder",
                    "residual_mask_policy": "invalid_placeholder",
                }
            )
            if _uses_mirage(family)
            else None
        ),
        "train_atom_count_prior": prior_evidence,
        "train_cache_evidence": cache_evidence,
        "sampling": sampling_evidence,
        "model": {
            "receipt_schema": receipt["schema"],
            "training_seed": receipt["seed"],
            "training_global_step": receipt["global_step"],
            "mattergen_commit": receipt["mattergen_commit"],
            "config_sha256": receipt["config_sha256"],
            "candidate_config_sha256": receipt[
                "candidate_config_sha256"
            ],
            "checkpoint_sha256": receipt["checkpoint_sha256"],
            "strict_checkpoint_restore": True,
            "random_initialization": True,
            "initial_checkpoint": None,
            "resume_used": False,
            "external_gemnet_scales_used": False,
            "element_mask_policy": element_mask_evidence,
            "orbdiff_training_only": orbdiff_generation_evidence,
            "hierarchical_head": hierarchical_head_evidence,
            "winner_soup": winner_soup_evidence,
            "terminal_ema": terminal_ema_selection_evidence,
            "runtime_source_tree_sha256": receipt[
                "runtime_source_tree_sha256"
            ],
            **overlay_status,
            "device_type": device.type,
        },
        "generation_wall_sec": round(float(elapsed), 6),
    }
    _write_json(out_dir / "manifest.json", manifest, indent=2)
    print(
        f"wrote {args.n} fixed request slots to {out_dir}; "
        f"status_counts={status_counts}"
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Direct-sample a sealed fixed-N, mirage, quotient-torus, or "
            "combined L3 research run without retries, candidate pools, "
            "or ranking."
        )
    )
    parser.add_argument(
        "--run",
        required=True,
        help="train_candidate.py output containing receipt/config/last.ckpt",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--mattergen-root", default=str(DEFAULT_MATTERGEN_ROOT)
    )
    parser.add_argument(
        "--candidate",
        choices=(
            "l2_control",
            "mattergen_fixedN_periodic2",
            "mattergen_fixedN_periodic2_basis24",
            "mattergen_fixedN_periodic2_globalmix",
            "mattergen_fixedN_periodic2_globalmix_localpair",
            "mattergen_fixedN_periodic2_globalmix_localpair_ema999",
            "mattergen_fixedN_periodic2_globalmix_late",
            "mattergen_fixedN_periodic2_globalmix_early_late",
            "mattergen_fixedN_periodic2_globalmix_phase_chem_moe",
            "mattergen_fixedN_periodic2_basis24_globalmix",
            "mattergen_fixedN_periodic2_hierhead",
            "mattergen_fixedN_periodic2_winner_soup",
            "mirage_m20",
            "mirage_m20_null025",
            "mirage_m20_periodic",
            "mirage_periodic_local4",
            "quotient_torus_flow",
            "quotient_torus_flow_pos1",
            "quotient_torus_metric27",
            "mirage_torus_m20",
            "mirage_torus_m20_periodic",
        ),
        help="optional expected candidate identity; mismatch fails closed",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return generate(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
