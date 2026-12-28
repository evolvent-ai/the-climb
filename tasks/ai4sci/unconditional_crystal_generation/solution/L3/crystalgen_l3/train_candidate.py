#!/usr/bin/env python3
"""Train one preregistered L3 research candidate from random initialization."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

from omegaconf import OmegaConf, open_dict

from crystalgen_l3.provenance import (
    EMPTY_GEMNET_SCALE_SHA256,
    prepare_sanitized_imports,
    MAX_TRAIN_SECONDS,
    seal_overlay_source,
    sha256_file,
    stage_sanitized_runtime_source,
)


HERE = Path(__file__).resolve().parent
# This module lives inside the crystalgen_l3 package; the sealed overlay root
# is the directory that contains that package.
OVERLAY_ROOT = HERE.parent
DEFAULT_MATTERGEN_ROOT = Path("/tmp/mattergen-mp20-official")
DEFAULT_CACHE = DEFAULT_MATTERGEN_ROOT / "datasets" / "cache" / "mp_20"
# Owner-v2 keeps the operator's original 1,600+200 probe split and extends
# only the wall policy for a separately authorized 6,800+400 full run.
# The signed training contract. The verifier's outer wall is this plus a
# separate data-preparation allowance, so the executed fit is pinned here.
FIT_BUDGET_SEC = 7_200
PROBE_CHECKPOINT_RESERVE_SECONDS = 200
FULL_CHECKPOINT_RESERVE_SECONDS = 400
EXPECTED_MATTERGEN_COMMIT = "a245cf2b7538eea6d873e6430b0e30c56d26c60e"
RECEIPT_SCHEMA = "hundred_climbs.crystalgen_sun.l3_research_run.v3"
PREPROCESSING_EVIDENCE_SCHEMA = (
    "hundred_climbs.crystalgen_sun.mp20_l2_preprocessing.v1"
)
BASIS24_PREPROCESSING_EVIDENCE_SCHEMA = (
    "hundred_climbs.crystalgen_sun.mp20_l2_plus_basis24_preprocessing.v1"
)
OFFICIAL_ELEMENT_MASK_TARGET = (
    "mattergen.denoiser.mask_disallowed_elements"
)
MIRAGE_ELEMENT_MASK_TARGET = (
    "crystalgen_l3.mirage.mask_mirage_logits"
)
HIERARCHICAL_HEAD_SCHEMA = "mattergen_fixedn_residual_group_period_v1"
HIERARCHICAL_MAPPING_SCHEMA = "iupac_group_period_real_z_1_100_v1"
HIERARCHICAL_MAPPING_SHA256 = (
    "5c9d7643a7afeb12394a41f451f34ebcd529b75ad9d1b796d0bf30a1d25bbb5c"
)
HIERARCHICAL_GROUP_RULE = (
    "channel_0=f_block_without_standard_group;"
    "channels_1_to_18=IUPAC_group;"
    "La_Z57_and_Ac_Z89=group_3"
)
HIERARCHICAL_PERIOD_RULE = "channels_0_to_6=periods_1_to_7"
HIERARCHICAL_COMBINATION_RULE = (
    "real_Z=residual_Z+(group_gZ+period_pZ)/sqrt(2);"
    "MASK_class_100=residual_only"
)
HIERARCHICAL_STRUCTURED_SCALE = 2.0**-0.5
HIERARCHICAL_ZERO_INITIALIZATION = "strict_zero_weight_and_bias"
PERIODIC2_FAMILIES = {
    "mattergen_fixedn_periodic",
    "mattergen_fixedn_periodic_hierhead",
}
BASIS24_SEED_OFFSET = 24_240_024
BASIS24_LOCAL_RANK_STRIDE = 1_000_003
BASIS24_SEED_FORMULA = (
    "train_seed + 24_240_024 + 1_000_003 * LOCAL_RANK"
)
BASIS24_GROUP_SHA256 = (
    "a4e51320d34d74302763d119cf9465c3d03acf96a20ec05d7fdaca7ff7faba49"
)
BASIS24_TRANSFORM_TARGET = (
    "crystalgen_l3.basis_globalmix.Basis24AfterPolar"
)
GLOBALMIX_GEMNET_TARGET = (
    "crystalgen_l3.basis_globalmix.MatterGenGlobalMixGemNetT"
)
LOCAL_PAIR_GEMNET_TARGET = (
    "crystalgen_l3.local_pair_aux."
    "MatterGenGlobalMixLocalPairGemNetT"
)
LOCAL_PAIR_DIFFUSION_TARGET = (
    "crystalgen_l3.local_pair_aux.LocalPairAuxDiffusionModule"
)
LOCAL_PAIR_INITIALIZATION_SEED_OFFSET = 397_569
LOCAL_PAIR_DECLARATION = {
    "schema": "mattergen_globalmix_clean_local_pair_aux_v1",
    "target_schema": (
        "clean_27_image_minimum_periodic_pair_distance_v1"
    ),
    "diffusion_schema": (
        "mattergen_official_loss_plus_local_pair_aux_v1"
    ),
    "insertion": (
        "training_only_final_atom_state_symmetric_pair_head"
    ),
    "initialization_schema": (
        "crystalgen_local_pair_private_initialization_v1"
    ),
    "initialization_seed_offset": (
        LOCAL_PAIR_INITIALIZATION_SEED_OFFSET
    ),
    "initialization_seed_formula": (
        "train_seed + 264192 + 133377"
    ),
    "hidden_width": 128,
    "rbf_count": 16,
    "local_cutoff_angstrom": 4.0,
    "huber_beta_angstrom": 0.25,
    "loss_weight": 0.05,
    "parameter_count": 133_377,
    "target_source": "same_clean_mp20_structure_only",
    "sampling_application": "disabled",
    "forbidden_inputs": [
        "property_columns",
        "formation_energy",
        "e_above_hull",
        "MatterSim",
        "S.U.N.",
        "stability",
        "novelty",
        "benchmark_thresholds",
    ],
}
STAGED_GLOBALMIX_GEMNET_TARGET = (
    "crystalgen_l3.staged_globalmix.MatterGenStagedGlobalMixGemNetT"
)
PHASE_CHEM_MOE_GEMNET_TARGET = (
    "crystalgen_l3.phase_chem_moe.MatterGenPhaseChemMoEGemNetT"
)
PHASE_CHEM_MOE_DIFFUSION_TARGET = (
    "crystalgen_l3.phase_chem_moe.PhaseChemMoEDiffusionModule"
)
PHASE_CHEM_MOE_LIGHTNING_TARGET = (
    "crystalgen_l3.phase_chem_moe.PhaseChemMoELightningModule"
)
TERMINAL_EMA_LIGHTNING_TARGET = (
    "crystalgen_l3.terminal_ema.TerminalEMALightningModule"
)
TERMINAL_EMA_DECLARATION = {
    "schema": "hundred_climbs.crystalgen_sun.terminal_denoiser_ema.v1",
    "decay": 0.999,
    "initialized": "after_ddp_sync",
    "update_event": "after_each_optimizer_step",
    "first_update_policy": "exact_copy",
    "averaged_state": "diffusion_module.model_full_state",
    "generation_selection": "terminal_checkpoint_ema_only",
    "external_or_historical_checkpoint": False,
}
WINNER_SOUP_GEMNET_TARGET = (
    "crystalgen_l3.winner_soup.MatterGenWinnerSoupGemNetT"
)
WINNER_SOUP_DIFFUSION_TARGET = (
    "crystalgen_l3.winner_soup.WinnerSoupDiffusionModule"
)
WINNER_SOUP_SCHEMA = (
    "mattergen_globalmix_parallel_phasechem_hierhead_soup_v1"
)
WINNER_SOUP_INSERTION = (
    "first_interaction_after_atom_skip_before_atom_edge_concat;"
    "dense_ffn_plus_parallel_phasechem_expert_residual"
)
WINNER_SOUP_EXPERT_SEED_OFFSET = 864_192
WINNER_SOUP_EXPERT_SEED_FORMULA = "train_seed + 864_192"
WINNER_SOUP_EXPERT_RESIDUAL_SCALE = 0.25
WINNER_SOUP_DIFFUSION_SCHEMA = (
    "mattergen_official_loss_plus_winner_soup_router_balance_v1"
)
UPSTREAM_GEMNET_TARGET = "mattergen.common.gemnet.gemnet.GemNetT"
GLOBALMIX_DECLARATION = {
    "schema": "mattergen_first_block_global_set_mixer_v1",
    "insertion": (
        "first_interaction_after_atom_skip_before_atom_edge_concat"
    ),
    "block_index": 0,
    "atom_width": 512,
    "bottleneck_width": 128,
    "num_heads": 4,
    "ffn_width": 256,
    "terminal_projection_initialization": "strict_zero_weight_and_bias",
    "parameter_count": 264_192,
    "private_initialization_schema": (
        "crystalgen_globalmix_private_initialization_v1"
    ),
    "private_initialization_seed_offset": 264_192,
    "private_initialization_seed_formula": "train_seed + 264_192",
    "private_initialization_rank_policy": (
        "identical_private_initialization_on_every_rank"
    ),
    "global_rng_contract": (
        "preserve_torch_cpu_and_all_initialized_cuda_rng_states_bitwise"
    ),
    "base_state_contract": (
        "all_preexisting_gemnet_state_bitwise_unchanged_by_installation"
    ),
}
STAGED_GLOBALMIX_COMMON = {
    "schema": "mattergen_stage_selected_global_set_mixers_v1",
    "insertion": (
        "selected_interaction_after_atom_skip_before_atom_edge_concat"
    ),
    "atom_width": 512,
    "bottleneck_width": 128,
    "num_heads": 4,
    "ffn_width": 256,
    "parameter_count_per_block": 264_192,
    "terminal_projection_initialization": "strict_zero_weight_and_bias",
    "private_initialization_schema": (
        "crystalgen_globalmix_private_initialization_v1"
    ),
    "private_initialization_seed_formula": (
        "train_seed + 264192 * (block_index + 1)"
    ),
    "private_initialization_rank_policy": (
        "identical_private_initialization_on_every_rank"
    ),
    "global_rng_contract": (
        "preserve_torch_cpu_and_all_initialized_cuda_rng_states_bitwise"
    ),
    "base_state_contract": (
        "all_preexisting_gemnet_state_bitwise_unchanged_by_installation"
    ),
}


def _staged_globalmix_declaration(block_indices: list[int]) -> dict:
    if block_indices not in ([3], [0, 3]):
        raise ValueError("invalid staged GlobalMix blocks")
    return {
        **STAGED_GLOBALMIX_COMMON,
        "block_indices": list(block_indices),
        "initialization_seed_offsets": [
            264_192 * (index + 1) for index in block_indices
        ],
        "total_parameter_count": 264_192 * len(block_indices),
    }
PHASE_CHEM_MOE_DECLARATION = {
    "schema": "mattergen_first_block_globalmix_phase_chem_moe_v1",
    "insertion": (
        "first_interaction_after_atom_skip_before_atom_edge_concat"
    ),
    "block_index": 0,
    "atom_width": 512,
    "bottleneck_width": 128,
    "num_heads": 4,
    "expert_count": 4,
    "top_k": 2,
    "expert_width": 32,
    "time_width": 512,
    "time_projection_width": 16,
    "composition_width": 5,
    "router_width": 149,
    "router_inputs": (
        "shared_timestep_encoding,current_invariant_state,"
        "current_noisy_period_group_summary"
    ),
    "router_scope": "one_top2_decision_per_crystal_shared_by_all_atoms",
    "expert_drop": False,
    "expert_overflow": False,
    "official_diffusion_targets_unchanged": True,
    "official_sampler_unchanged": True,
    "router_balance_weight": 0.001,
    "diffusion_wrapper_schema": (
        "mattergen_official_loss_plus_phase_chem_router_balance_v1"
    ),
    "terminal_projection_initialization": "strict_zero_weight_and_bias",
    "parameter_count": 240_786,
    "dense_globalmix_parameter_count": 264_192,
    "private_initialization_schema": (
        "crystalgen_phase_chem_moe_private_initialization_v1"
    ),
    "private_initialization_seed_offset": 240_786,
    "private_initialization_seed_formula": "train_seed + 240_786",
    "private_initialization_rank_policy": (
        "identical_private_initialization_on_every_rank"
    ),
    "global_rng_contract": (
        "preserve_torch_cpu_and_all_initialized_cuda_rng_states_bitwise"
    ),
    "base_state_contract": (
        "all_preexisting_gemnet_state_bitwise_unchanged_by_installation"
    ),
    "allowed_router_inputs": [
        "shared_timestep_encoding",
        "current_invariant_state",
        "current_noisy_atomic_numbers_period_group_summary",
    ],
    "forbidden_router_inputs": [
        "clean_targets",
        "clean_coordinates",
        "clean_lattice",
        "property_columns",
        "row_id",
        "formation_energy",
        "e_above_hull",
        "MatterSim",
        "S.U.N.",
    ],
}
WINNER_SOUP_DECLARATION = {
    "schema": WINNER_SOUP_SCHEMA,
    "insertion": WINNER_SOUP_INSERTION,
    "dense_globalmix": dict(GLOBALMIX_DECLARATION),
    "parallel_phase_chem_expert": dict(PHASE_CHEM_MOE_DECLARATION),
    "expert_residual_scale": WINNER_SOUP_EXPERT_RESIDUAL_SCALE,
    "expert_initialization_seed_offset": WINNER_SOUP_EXPERT_SEED_OFFSET,
    "expert_initialization_seed_formula": WINNER_SOUP_EXPERT_SEED_FORMULA,
    "expert_initialization_schema": (
        "crystalgen_winner_soup_expert_private_initialization_v1"
    ),
    "diffusion_wrapper_schema": WINNER_SOUP_DIFFUSION_SCHEMA,
    "basis24_included": False,
    "basis24_exclusion_reason": (
        "parent-relative GlobalMix stability evidence was negative"
    ),
    "official_AXL_targets_unchanged": True,
    "official_sampler_unchanged": True,
    "router_balance_weight": 0.001,
}
ORBDIFF_LIGHTNING_TARGET = (
    "crystalgen_l3.orbdiff_wn.OrbDiffKeyedLightningModule"
)
ORBDIFF_LOSS_TARGET = "crystalgen_l3.orbdiff_wn.OrbDiffWNMaterialsLoss"
ORBDIFF_SEED_OFFSET = 63_541_927
ORBDIFF_SEED_FORMULA = "train_seed + 63_541_927"
ORBDIFF_COMMON_DECLARATION = {
    "schema": "mattergen_global_translation_orbdiff_wn_v1",
    "orbit": "whole_crystal_global_fractional_torus_translation",
    "identity_candidate_included": True,
    "shift_scale": 2.0,
    "max_offset_integer": 3,
    "candidate_chunk_size": 8,
    "target_accumulation_dtype": "float32",
    "importance_weight_scope": "whole_crystal",
    "position_target_only": True,
    "official_atom_loss_unchanged": True,
    "official_cell_loss_unchanged": True,
    "official_field_weights": {
        "atomic_numbers": 1.0,
        "cell": 1.0,
        "pos": 0.1,
    },
    "additional_denoiser_forwards_per_batch": 0,
    "additional_trainable_parameters": 0,
    "training_only": True,
    "generation_sampler": "official_mattergen_unchanged",
    "rng_key_schema": "crystalgen_orbdiff_explicit_step_key_v1",
    "rng_key_fields": [
        "schema_version",
        "stage",
        "epoch",
        "batch_idx",
        "global_step",
        "global_rank",
    ],
    "seed_offset": ORBDIFF_SEED_OFFSET,
    "seed_formula": ORBDIFF_SEED_FORMULA,
    "implicit_rng_allowed": False,
}
BASIS24_DECLARATION = {
    "schema": "proper_signed_permutation_train_view_v1",
    "group_size": 24,
    "group_sha256": BASIS24_GROUP_SHA256,
    "determinant": 1,
    "train_seed_source": "training_cli_seed",
    "seed_offset": BASIS24_SEED_OFFSET,
    "local_rank_stride": BASIS24_LOCAL_RANK_STRIDE,
    "seed_formula": BASIS24_SEED_FORMULA,
    "rank_stream_schema": "crystalgen_basis24_private_rng_v1",
    "placement": "train_dataset_only_after_official_prefix",
    "sampling_application": "disabled",
}


def candidate_uses_basis24(candidate_definition: dict) -> bool:
    """Return whether this fixed-N periodic candidate owns train views."""

    return "basis24" in candidate_definition


def candidate_uses_globalmix(candidate_definition: dict) -> bool:
    """Return whether this fixed-N periodic candidate changes GemNet."""

    return "globalmix" in candidate_definition


def candidate_uses_staged_globalmix(candidate_definition: dict) -> bool:
    """Return whether global communication is inserted by stage."""

    return "staged_globalmix" in candidate_definition


def candidate_uses_local_pair(candidate_definition: dict) -> bool:
    """Return whether clean local-pair self-supervision is active."""

    return "local_pair_aux" in candidate_definition


def candidate_uses_terminal_ema(candidate_definition: dict) -> bool:
    """Return whether the terminal checkpoint selects train-time EMA."""

    return "terminal_ema" in candidate_definition


def candidate_uses_phase_chem_moe(candidate_definition: dict) -> bool:
    """Return whether this candidate replaces GlobalMix's dense FFN."""

    return "phase_chem_moe" in candidate_definition


def candidate_uses_winner_soup(candidate_definition: dict) -> bool:
    """Return whether all compatible model winners are composed."""

    return "winner_soup" in candidate_definition


def candidate_uses_orbdiff(candidate_definition: dict) -> bool:
    """Return whether this candidate replaces the training position target."""

    return "orbdiff_wn" in candidate_definition


def _orbdiff_declaration(num_orbit_samples: int) -> dict:
    if num_orbit_samples not in {1, 16}:
        raise ValueError("formal OrbDiff factorial supports only K=1 or K=16")
    return {
        **ORBDIFF_COMMON_DECLARATION,
        "num_orbit_samples": int(num_orbit_samples),
        "k1_exact_upstream_delegation": num_orbit_samples == 1,
        "proposal_rng_draws_per_batch": (
            0 if num_orbit_samples == 1 else 1
        ),
    }


# The cache is verified in two halves because only one half is portable.
#
# The integer and identifier arrays are exact: which structures, how many atoms
# each has, and which elements they contain. Those bytes are reproducible on any
# machine and they are what an attacker would have to change to train on a
# different corpus, so they keep a bitwise seal.
#
# The float64 geometry is NOT bitwise reproducible. csv_to_dataset runs each
# structure through get_primitive_structure() and a Niggli reduction, and that
# arithmetic lands on different last bits on different CPUs. Measured between
# this task's own two target machines: cell.npy differs in 10 of 244,224
# elements at 3.6e-15, and that noise flips which side of a cell boundary a
# fractional coordinate falls on, so 20% of pos.npy differs by exactly 1.0 --
# whole lattice translations, physically the same crystal. A sha256 cannot
# survive that, and pinning one made the reference solution unrunnable anywhere
# except the machine the seal was minted on.
#
# The geometry is therefore pinned through quantities that are invariant under
# exactly the difference that occurs. Cell volumes are unaffected by the last-bit
# noise, and exp(2*pi*i*x) has period one, so an integer translation of a
# fractional coordinate cancels identically. Both target machines agree on every
# one of these to the last digit float64 prints; the tolerance below is seven
# orders of magnitude looser than that, to leave room for a third machine.
MP20_TRAIN_EXACT_FILES = {
    "atomic_numbers.npy": {
        "sha256": "11bc5552f4b7cc2f3f3a43b2124798d7b8152b73f32f666fee3465cdd3872c9c",
        "shape": (279_553,),
        "dtype": "int64",
    },
    "num_atoms.npy": {
        "sha256": "b14e95af8a6b7dcb3b55b97deadffab4a29c29add00864239ed90a760af1e0e4",
        "shape": (27_136,),
        "dtype": "int64",
    },
    "structure_id.npy": {
        "sha256": "b10a55a76c621640bd4ce3c258c20252b544e1202e1281f661fa8bf9967b5571",
        "shape": (27_136,),
        "dtype": "<U10",
    },
}

MP20_TRAIN_GEOMETRY_FILES = {
    "cell.npy": {"shape": (27_136, 3, 3), "dtype": "float64"},
    "pos.npy": {"shape": (279_553, 3), "dtype": "float64"},
}

MP20_TRAIN_GEOMETRY_INVARIANTS = {
    "cell_volume_sum": 5355279.254445209,
    "cell_volume_min": 10.772107427351386,
    "cell_volume_max": 1860.4512860403968,
    "cell_metric_trace_sum": 3644734.53116454,
    "pos_structure_factor_1": [
        870.1906337909032, 307.54490764590594, 1489.191048348005,
        -424.78991135718854, 393.99955466408414, -346.8244541401456,
    ],
    "pos_structure_factor_2": [
        5513.358731206742, 3437.559394786434, -1515.1884927582823,
        300.02177225816973, -1027.339919922828, -985.8750989284559,
    ],
}

MP20_TRAIN_GEOMETRY_RTOL = 1e-9

MP20_TRAIN_FILES = dict(MP20_TRAIN_EXACT_FILES)
MP20_TRAIN_FILES.update(MP20_TRAIN_GEOMETRY_FILES)


def element_mask_policy_for_family(family: str) -> dict:
    """Declare the train/sampling split for one candidate family.

    MatterGen's public ``mattergen-generate`` entry point injects the official
    supported-element mask only while constructing the generation model.  The
    base-family training config therefore remains unmodified.  Mirage needs
    its extended NULL-aware mask in the model config, but the upstream
    denoiser still applies it only when ``self.training`` is false.
    """

    if family in {
        "mattergen_control",
        "mattergen_fixedn_periodic",
        "mattergen_fixedn_periodic_hierhead",
        "quotient_torus_flow",
        "quotient_torus_metric27",
    }:
        generation_config = {
            "_target_": OFFICIAL_ELEMENT_MASK_TARGET,
            "_partial_": True,
        }
        return {
            "name": "mattergen_official_supported_elements",
            "training_application": "inactive",
            "sampling_application": "enabled",
            "allowed_output_states": "SELECTED_ATOMIC_NUMBERS",
            "training_config": None,
            "generation_config": generation_config,
        }
    if family in {"mirage", "mirage_quotient_torus_flow"}:
        mask_config = {
            "_target_": MIRAGE_ELEMENT_MASK_TARGET,
            "_partial_": True,
        }
        return {
            "name": "mirage_selected_elements_plus_null",
            "training_application": "inactive",
            "sampling_application": "enabled",
            "allowed_output_states": (
                "NULL_ATOM+SELECTED_ATOMIC_NUMBERS"
            ),
            "training_config": dict(mask_config),
            "generation_config": dict(mask_config),
        }
    raise ValueError(f"unknown candidate family for element mask: {family}")


CANDIDATES = {
    "l2_control": {
        "family": "mattergen_control",
        "element_mask_policy": element_mask_policy_for_family(
            "mattergen_control"
        ),
    },
    "mattergen_fixedN_periodic2": {
        "family": "mattergen_fixedn_periodic",
        "periodic_features": True,
        "periodic_feature_schema": "normalized_period_group_v1",
        "atom_state_indexing": (
            "runtime_Z_minus_1_real_0_99_mask_100"
        ),
        "element_mask_policy": element_mask_policy_for_family(
            "mattergen_fixedn_periodic"
        ),
    },
    "mattergen_fixedN_periodic2_hierhead": {
        "family": "mattergen_fixedn_periodic_hierhead",
        "periodic_features": True,
        "periodic_feature_schema": "normalized_period_group_v1",
        "atom_state_indexing": (
            "runtime_Z_minus_1_real_0_99_mask_100"
        ),
        "hierarchical_head": {
            "head_schema": HIERARCHICAL_HEAD_SCHEMA,
            "input_hidden_dim": 512,
            "mapping_schema": HIERARCHICAL_MAPPING_SCHEMA,
            "mapping_sha256": HIERARCHICAL_MAPPING_SHA256,
            "group_channels": 19,
            "period_channels": 7,
            "group_rule": HIERARCHICAL_GROUP_RULE,
            "period_rule": HIERARCHICAL_PERIOD_RULE,
            "combination_rule": HIERARCHICAL_COMBINATION_RULE,
            "structured_scale": HIERARCHICAL_STRUCTURED_SCALE,
            "structured_terminal_initialization": (
                HIERARCHICAL_ZERO_INITIALIZATION
            ),
            "mapping_source": (
                "fixed_architecture_constants_not_sample_metadata"
            ),
        },
        "element_mask_policy": element_mask_policy_for_family(
            "mattergen_fixedn_periodic_hierhead"
        ),
    },
    "mattergen_fixedN_periodic2_winner_soup": {
        "family": "mattergen_fixedn_periodic_hierhead",
        "periodic_features": True,
        "periodic_feature_schema": "normalized_period_group_v1",
        "atom_state_indexing": (
            "runtime_Z_minus_1_real_0_99_mask_100"
        ),
        "hierarchical_head": {
            "head_schema": HIERARCHICAL_HEAD_SCHEMA,
            "input_hidden_dim": 512,
            "mapping_schema": HIERARCHICAL_MAPPING_SCHEMA,
            "mapping_sha256": HIERARCHICAL_MAPPING_SHA256,
            "group_channels": 19,
            "period_channels": 7,
            "group_rule": HIERARCHICAL_GROUP_RULE,
            "period_rule": HIERARCHICAL_PERIOD_RULE,
            "combination_rule": HIERARCHICAL_COMBINATION_RULE,
            "structured_scale": HIERARCHICAL_STRUCTURED_SCALE,
            "structured_terminal_initialization": (
                HIERARCHICAL_ZERO_INITIALIZATION
            ),
            "mapping_source": (
                "fixed_architecture_constants_not_sample_metadata"
            ),
        },
        "winner_soup": dict(WINNER_SOUP_DECLARATION),
        "element_mask_policy": element_mask_policy_for_family(
            "mattergen_fixedn_periodic_hierhead"
        ),
    },
    "mattergen_fixedN_periodic2_globalmix_phase_chem_residual": {
        "family": "mattergen_fixedn_periodic",
        "periodic_features": True,
        "periodic_feature_schema": "normalized_period_group_v1",
        "atom_state_indexing": (
            "runtime_Z_minus_1_real_0_99_mask_100"
        ),
        # A clean factorial ablation of the winner soup: preserve the exact
        # GlobalMix + parallel scaled Phase/Chem expert path, but keep the
        # upstream MatterGen element head (no HierHead).
        "winner_soup": dict(WINNER_SOUP_DECLARATION),
        "element_mask_policy": element_mask_policy_for_family(
            "mattergen_fixedn_periodic"
        ),
    },
    "mattergen_fixedN_periodic2_basis24": {
        "family": "mattergen_fixedn_periodic",
        "periodic_features": True,
        "periodic_feature_schema": "normalized_period_group_v1",
        "atom_state_indexing": (
            "runtime_Z_minus_1_real_0_99_mask_100"
        ),
        "basis24": dict(BASIS24_DECLARATION),
        "element_mask_policy": element_mask_policy_for_family(
            "mattergen_fixedn_periodic"
        ),
    },
    "mattergen_fixedN_periodic2_globalmix": {
        "family": "mattergen_fixedn_periodic",
        "periodic_features": True,
        "periodic_feature_schema": "normalized_period_group_v1",
        "atom_state_indexing": (
            "runtime_Z_minus_1_real_0_99_mask_100"
        ),
        "globalmix": dict(GLOBALMIX_DECLARATION),
        "element_mask_policy": element_mask_policy_for_family(
            "mattergen_fixedn_periodic"
        ),
    },
    "mattergen_fixedN_periodic2_globalmix_localpair": {
        "family": "mattergen_fixedn_periodic",
        "periodic_features": True,
        "periodic_feature_schema": "normalized_period_group_v1",
        "atom_state_indexing": (
            "runtime_Z_minus_1_real_0_99_mask_100"
        ),
        "globalmix": dict(GLOBALMIX_DECLARATION),
        "local_pair_aux": dict(LOCAL_PAIR_DECLARATION),
        "element_mask_policy": element_mask_policy_for_family(
            "mattergen_fixedn_periodic"
        ),
    },
    "mattergen_fixedN_periodic2_globalmix_localpair_ema999": {
        "family": "mattergen_fixedn_periodic",
        "periodic_features": True,
        "periodic_feature_schema": "normalized_period_group_v1",
        "atom_state_indexing": (
            "runtime_Z_minus_1_real_0_99_mask_100"
        ),
        "globalmix": dict(GLOBALMIX_DECLARATION),
        "local_pair_aux": dict(LOCAL_PAIR_DECLARATION),
        "terminal_ema": dict(TERMINAL_EMA_DECLARATION),
        "element_mask_policy": element_mask_policy_for_family(
            "mattergen_fixedn_periodic"
        ),
    },
    "mattergen_fixedN_periodic2_globalmix_late": {
        "family": "mattergen_fixedn_periodic",
        "periodic_features": True,
        "periodic_feature_schema": "normalized_period_group_v1",
        "atom_state_indexing": (
            "runtime_Z_minus_1_real_0_99_mask_100"
        ),
        "staged_globalmix": _staged_globalmix_declaration([3]),
        "element_mask_policy": element_mask_policy_for_family(
            "mattergen_fixedn_periodic"
        ),
    },
    "mattergen_fixedN_periodic2_globalmix_early_late": {
        "family": "mattergen_fixedn_periodic",
        "periodic_features": True,
        "periodic_feature_schema": "normalized_period_group_v1",
        "atom_state_indexing": (
            "runtime_Z_minus_1_real_0_99_mask_100"
        ),
        "staged_globalmix": _staged_globalmix_declaration([0, 3]),
        "element_mask_policy": element_mask_policy_for_family(
            "mattergen_fixedn_periodic"
        ),
    },
    "mattergen_fixedN_periodic2_globalmix_phase_chem_moe": {
        "family": "mattergen_fixedn_periodic",
        "periodic_features": True,
        "periodic_feature_schema": "normalized_period_group_v1",
        "atom_state_indexing": (
            "runtime_Z_minus_1_real_0_99_mask_100"
        ),
        "phase_chem_moe": dict(PHASE_CHEM_MOE_DECLARATION),
        "element_mask_policy": element_mask_policy_for_family(
            "mattergen_fixedn_periodic"
        ),
    },
    "mattergen_fixedN_periodic2_basis24_globalmix": {
        "family": "mattergen_fixedn_periodic",
        "periodic_features": True,
        "periodic_feature_schema": "normalized_period_group_v1",
        "atom_state_indexing": (
            "runtime_Z_minus_1_real_0_99_mask_100"
        ),
        "basis24": dict(BASIS24_DECLARATION),
        "globalmix": dict(GLOBALMIX_DECLARATION),
        "element_mask_policy": element_mask_policy_for_family(
            "mattergen_fixedn_periodic"
        ),
    },
    "mattergen_fixedN_periodic2_orbdiff_k1": {
        "family": "mattergen_fixedn_periodic",
        "periodic_features": True,
        "periodic_feature_schema": "normalized_period_group_v1",
        "atom_state_indexing": "runtime_Z_minus_1_real_0_99_mask_100",
        "orbdiff_wn": _orbdiff_declaration(1),
        "element_mask_policy": element_mask_policy_for_family(
            "mattergen_fixedn_periodic"
        ),
    },
    "mattergen_fixedN_periodic2_globalmix_orbdiff_k1": {
        "family": "mattergen_fixedn_periodic",
        "periodic_features": True,
        "periodic_feature_schema": "normalized_period_group_v1",
        "atom_state_indexing": "runtime_Z_minus_1_real_0_99_mask_100",
        "globalmix": dict(GLOBALMIX_DECLARATION),
        "orbdiff_wn": _orbdiff_declaration(1),
        "element_mask_policy": element_mask_policy_for_family(
            "mattergen_fixedn_periodic"
        ),
    },
    "mattergen_fixedN_periodic2_orbdiff_wn_k16": {
        "family": "mattergen_fixedn_periodic",
        "periodic_features": True,
        "periodic_feature_schema": "normalized_period_group_v1",
        "atom_state_indexing": "runtime_Z_minus_1_real_0_99_mask_100",
        "orbdiff_wn": _orbdiff_declaration(16),
        "element_mask_policy": element_mask_policy_for_family(
            "mattergen_fixedn_periodic"
        ),
    },
    "mattergen_fixedN_periodic2_globalmix_orbdiff_wn_k16": {
        "family": "mattergen_fixedn_periodic",
        "periodic_features": True,
        "periodic_feature_schema": "normalized_period_group_v1",
        "atom_state_indexing": "runtime_Z_minus_1_real_0_99_mask_100",
        "globalmix": dict(GLOBALMIX_DECLARATION),
        "orbdiff_wn": _orbdiff_declaration(16),
        "element_mask_policy": element_mask_policy_for_family(
            "mattergen_fixedn_periodic"
        ),
    },
    "mirage_m20": {
        "family": "mirage",
        "slot_count": 20,
        "null_type_weight": 0.5,
        "periodic_features": False,
        "element_mask_policy": element_mask_policy_for_family("mirage"),
    },
    "mirage_m20_null025": {
        "family": "mirage",
        "slot_count": 20,
        "null_type_weight": 0.25,
        "periodic_features": False,
        "element_mask_policy": element_mask_policy_for_family("mirage"),
    },
    "mirage_m20_periodic": {
        "family": "mirage",
        "slot_count": 20,
        "null_type_weight": 0.5,
        "periodic_features": True,
        "element_mask_policy": element_mask_policy_for_family("mirage"),
    },
    "mirage_periodic_local4": {
        "family": "mirage",
        "slot_policy": "local_slack_v1",
        "max_slots": 20,
        "slack": 4,
        "train_hint_delta": [-4, 4],
        "train_hint_distribution": "discrete_uniform",
        "sampling_hint_source": "mp20_train_marginal",
        "slot_accounting_expectation": {
            "train_mean_slots": 13.72759843422432,
            "train_mean_null_slots": 3.425674790356394,
            "sampling_mean_slots": 13.815669221698114,
        },
        "null_type_weight": 0.5,
        "periodic_features": True,
        "element_mask_policy": element_mask_policy_for_family("mirage"),
    },
    "quotient_torus_flow": {
        "family": "quotient_torus_flow",
        "pos_weight": 0.1,
        "element_mask_policy": element_mask_policy_for_family(
            "quotient_torus_flow"
        ),
    },
    "quotient_torus_flow_pos1": {
        "family": "quotient_torus_flow",
        "pos_weight": 1.0,
        "element_mask_policy": element_mask_policy_for_family(
            "quotient_torus_flow"
        ),
    },
    "quotient_torus_metric27": {
        "family": "quotient_torus_metric27",
        "pos_weight": 1.0,
        "periodic_image_rule": "lattice_metric_27",
        "image_shift_radius": 1,
        "element_mask_policy": element_mask_policy_for_family(
            "quotient_torus_metric27"
        ),
    },
    "mirage_torus_m20": {
        "family": "mirage_quotient_torus_flow",
        "slot_count": 20,
        "null_type_weight": 0.5,
        "periodic_features": False,
        "pos_weight": 1.0,
        "element_mask_policy": element_mask_policy_for_family(
            "mirage_quotient_torus_flow"
        ),
    },
    "mirage_torus_m20_periodic": {
        "family": "mirage_quotient_torus_flow",
        "slot_count": 20,
        "null_type_weight": 0.5,
        "periodic_features": True,
        "pos_weight": 1.0,
        "element_mask_policy": element_mask_policy_for_family(
            "mirage_quotient_torus_flow"
        ),
    },
}


def _sha256(path: Path) -> str:
    return sha256_file(path)


def _git_head(root: Path) -> str:
    import subprocess

    completed = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return completed.stdout.strip().lower()


def _require_clean_mattergen_package(root: Path) -> None:
    import subprocess

    completed = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "mattergen",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if completed.stdout.strip():
        raise RuntimeError(
            "pinned MatterGen Python package has local modifications"
        )


def _reject_oracle_environment() -> None:
    forbidden = (
        "TASK_REFERENCE_POOL",
        "TASK_COVERAGE_POOL",
        "TASK_MATTERSIM_CHECKPOINT",
        "TASK_GRADER_ROOT",
        "TASK_HIDDEN_TEST",
    )
    present = [name for name in forbidden if os.environ.get(name)]
    if present:
        raise RuntimeError(
            "research training refuses benchmark/oracle mounts: "
            + ", ".join(present)
        )


def _mp20_geometry_invariants(train: Path) -> dict:
    """Reduce the float64 geometry to quantities every machine agrees on.

    Volumes ignore the last-bit noise in the reduced lattice, and the two
    structure factors ignore whole-lattice translations of a fractional
    coordinate because exp(2*pi*i*x) has period one -- which is exactly the
    difference the reduction produces from one CPU to the next.
    """
    import numpy as np

    cell = np.load(train / "cell.npy", allow_pickle=False)
    pos = np.load(train / "pos.npy", allow_pickle=False)
    if not (np.isfinite(cell).all() and np.isfinite(pos).all()):
        raise RuntimeError("MP-20 geometry contains non-finite values")
    volume = np.abs(np.linalg.det(cell))
    metric = cell @ np.transpose(cell, (0, 2, 1))
    first = np.exp(2j * np.pi * pos).sum(axis=0)
    second = np.exp(4j * np.pi * pos).sum(axis=0)
    return {
        "cell_volume_sum": float(volume.sum()),
        "cell_volume_min": float(volume.min()),
        "cell_volume_max": float(volume.max()),
        "cell_metric_trace_sum": float(
            np.trace(metric, axis1=1, axis2=2).sum()
        ),
        "pos_structure_factor_1": [float(v) for v in first.real]
        + [float(v) for v in first.imag],
        "pos_structure_factor_2": [float(v) for v in second.real]
        + [float(v) for v in second.imag],
    }


def _verify_mp20_train_cache(cache: Path) -> dict:
    import numpy as np

    train = cache / "train"
    inventory = {path.name for path in train.iterdir()}
    if inventory != set(MP20_TRAIN_FILES):
        raise RuntimeError(
            "MP-20 train directory has files outside the five-file task seal"
        )
    observed = {}
    for filename, expected in MP20_TRAIN_FILES.items():
        path = train / filename
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"sealed MP-20 train file is not regular: {path}")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if (
            tuple(array.shape) != expected["shape"]
            or str(array.dtype) != expected["dtype"]
        ):
            raise RuntimeError(
                f"MP-20 train file does not match the task seal: {filename}"
            )
        record = {"shape": list(array.shape), "dtype": str(array.dtype)}
        if filename in MP20_TRAIN_EXACT_FILES:
            digest = _sha256(path)
            if digest != expected["sha256"]:
                raise RuntimeError(
                    f"MP-20 train file does not match the task seal: {filename}"
                )
            record["sha256"] = digest
        observed[filename] = record

    invariants = _mp20_geometry_invariants(train)
    for key, pinned in MP20_TRAIN_GEOMETRY_INVARIANTS.items():
        seen = invariants[key]
        pinned_values = pinned if isinstance(pinned, list) else [pinned]
        seen_values = seen if isinstance(seen, list) else [seen]
        if len(pinned_values) != len(seen_values):
            raise RuntimeError(f"MP-20 geometry invariant shape changed: {key}")
        for want, got in zip(pinned_values, seen_values):
            if abs(got - want) > MP20_TRAIN_GEOMETRY_RTOL * max(abs(want), 1.0):
                raise RuntimeError(
                    "MP-20 geometry does not match the task seal: "
                    f"{key} ({got!r} vs {want!r})"
                )
    observed["cell.npy"]["invariants"] = {
        key: value for key, value in invariants.items() if key.startswith("cell_")
    }
    observed["pos.npy"]["invariants"] = {
        key: value for key, value in invariants.items() if key.startswith("pos_")
    }

    counts = np.load(
        train / "num_atoms.npy", mmap_mode="r", allow_pickle=False
    )
    if (
        int(counts.sum()) != 279_553
        or int(counts.min()) != 1
        or int(counts.max()) != 20
    ):
        raise RuntimeError("MP-20 atom-count invariants failed")
    return {
        "schema": "hundred_climbs.crystalgen_sun.mp20_train_seal.v3",
        "split": "train",
        "structure_count": 27_136,
        "atom_count": 279_553,
        "files": observed,
        "property_files_present": False,
        "cache_representation": (
            "official_mattergen_raw_reduced_lattice_before_runtime_transform"
        ),
    }


def _callable_source_sha256(value) -> str:
    import inspect

    return hashlib.sha256(inspect.getsource(value).encode()).hexdigest()


def _plain_transform_list(value) -> list[dict]:
    plain = _plain_config_value(value)
    if not isinstance(plain, list) or not all(
        isinstance(item, dict) for item in plain
    ):
        raise ValueError("MP-20 transform chain is not a list of mappings")
    return plain


def verify_exact_l2_preprocessing(
    config,
    *,
    cache: Path,
    candidate_definition: dict,
    training_seed: int | None = None,
) -> dict:
    """Bind L3 to L2 preprocessing plus declared train-only transforms."""

    from mattergen.common.data.dataset import CrystalDataset
    from mattergen.common.data.transform import (
        set_chemical_system_string,
        symmetrize_lattice,
    )
    from mattergen.common.utils.data_utils import (
        compute_lattice_polar_decomposition,
    )

    cache = cache.resolve()
    if Path(str(config.data_module.root_dir)).resolve() != cache:
        raise ValueError("MP-20 preprocessing root is not the sealed raw cache")
    train_dataset = config.data_module.train_dataset
    if (
        str(config.data_module._target_)
        != "mattergen.common.data.datamodule.CrystDataModule"
        or str(train_dataset._target_)
        != (
            "mattergen.common.data.dataset."
            "CrystalDataset.from_cache_path"
        )
    ):
        raise ValueError("MP-20 training does not use the official data loader")
    if Path(str(train_dataset.cache_path)).resolve() != cache / "train":
        raise ValueError("MP-20 train dataset escaped the sealed raw cache")
    if (
        list(config.data_module.properties) != []
        or list(train_dataset.properties) != []
    ):
        raise ValueError("MP-20 preprocessing is not structure-only")
    expected_dataset_transforms = [
        {
            "_target_": (
                "mattergen.common.data.dataset_transform."
                "filter_sparse_properties"
            ),
            "_partial_": True,
        }
    ]
    if (
        _plain_transform_list(config.data_module.dataset_transforms)
        != expected_dataset_transforms
        or _plain_transform_list(train_dataset.dataset_transforms)
        != expected_dataset_transforms
    ):
        raise ValueError(
            "MP-20 dataset transform chain differs from formal L2"
        )

    official_prefix = [
        {
            "_target_": (
                "mattergen.common.data.transform.symmetrize_lattice"
            ),
            "_partial_": True,
        },
        {
            "_target_": (
                "mattergen.common.data.transform."
                "set_chemical_system_string"
            ),
            "_partial_": True,
        },
    ]
    family = str(candidate_definition["family"])
    uses_basis24 = candidate_uses_basis24(candidate_definition)
    expected_shared = list(official_prefix)
    expected_train = list(official_prefix)
    if family in {"mirage", "mirage_quotient_torus_flow"}:
        if candidate_definition.get("slot_policy") == "local_slack_v1":
            candidate_transform = (
                {
                    "_target_": "crystalgen_l3.mirage.PadLocalMirageAtoms",
                    "max_slots": int(candidate_definition["max_slots"]),
                    "slack": int(candidate_definition["slack"]),
                    "hint_delta_min": int(
                        candidate_definition["train_hint_delta"][0]
                    ),
                    "hint_delta_max": int(
                        candidate_definition["train_hint_delta"][1]
                    ),
                }
            )
        else:
            candidate_transform = (
                {
                    "_target_": "crystalgen_l3.mirage.PadMirageAtoms",
                    "slot_count": int(candidate_definition["slot_count"]),
                }
            )
        # Historical Mirage transforms are part of the module transform list.
        expected_shared.append(candidate_transform)
        expected_train.append(candidate_transform)
    elif uses_basis24:
        declaration = candidate_definition.get("basis24")
        if declaration != BASIS24_DECLARATION:
            raise ValueError("Basis-24 candidate declaration changed")
        if training_seed is None:
            raise ValueError("Basis-24 verification requires training_seed")
        expected_train.append(
            {
                "_target_": BASIS24_TRANSFORM_TARGET,
                "train_seed": int(training_seed),
                "seed_offset": int(declaration["seed_offset"]),
                "local_rank_stride": int(
                    declaration["local_rank_stride"]
                ),
                "seed_formula": declaration["seed_formula"],
                "group_sha256": declaration["group_sha256"],
                "stream_schema": declaration["rank_stream_schema"],
            }
        )
    module_transforms = _plain_transform_list(
        config.data_module.transforms
    )
    train_transforms = _plain_transform_list(train_dataset.transforms)
    if (
        module_transforms != expected_shared
        or train_transforms != expected_train
    ):
        raise ValueError(
            "MP-20 transform scope/order differs from L2 plus the "
            "registered candidate-only transform"
        )
    if uses_basis24 and any(
        item.get("_target_") == BASIS24_TRANSFORM_TARGET
        for item in module_transforms
    ):
        raise ValueError("Basis-24 polluted the shared transform chain")
    if (
        uses_basis24
        and int(config.data_module.num_workers.train) != 0
    ):
        raise ValueError(
            "stateful Basis-24 RNG requires the preregistered zero-worker path"
        )
    if sum(
        item.get("_target_")
        == "mattergen.common.data.transform.symmetrize_lattice"
        for item in train_transforms
    ) != 1:
        raise ValueError(
            "MP-20 lattice must be symmetrized exactly once at runtime"
        )

    source_sha256 = {
        (
            "mattergen.common.data.dataset."
            "CrystalDataset.__getitem__"
        ): _callable_source_sha256(CrystalDataset.__getitem__),
        (
            "mattergen.common.data.transform."
            "symmetrize_lattice"
        ): _callable_source_sha256(symmetrize_lattice),
        (
            "mattergen.common.utils.data_utils."
            "compute_lattice_polar_decomposition"
        ): _callable_source_sha256(
            compute_lattice_polar_decomposition
        ),
        (
            "mattergen.common.data.transform."
            "set_chemical_system_string"
        ): _callable_source_sha256(set_chemical_system_string),
    }
    if uses_basis24:
        from crystalgen_l3.basis_globalmix import Basis24AfterPolar

        source_sha256[BASIS24_TRANSFORM_TARGET + ".__call__"] = (
            _callable_source_sha256(Basis24AfterPolar.__call__)
        )
    expected_source_sha256 = {
        (
            "mattergen.common.data.dataset."
            "CrystalDataset.__getitem__"
        ): "f5b9e4b1cc660de180b308bd2169ca25c29a8fd8aaf30bb1a2bfd7bb9ec52100",
        (
            "mattergen.common.data.transform."
            "symmetrize_lattice"
        ): "7cf8e176843ba32937ce17ac930d709431df6d47cc72b592b6ee305e8851f0b6",
        (
            "mattergen.common.utils.data_utils."
            "compute_lattice_polar_decomposition"
        ): "a1010b697bedf88d6a25493b00ec7ade5e2dcd19ddf9ba05df1efe4d9e2d08d0",
        (
            "mattergen.common.data.transform."
            "set_chemical_system_string"
        ): "645a64b2923996f68a42d7e6ed244e3017421649e428f0dfa4ee9fed2ebf9b9a",
    }
    observed_official_source = {
        key: source_sha256[key] for key in expected_source_sha256
    }
    if observed_official_source != expected_source_sha256:
        raise ValueError("pinned MatterGen preprocessing source changed")
    evidence = {
        "schema": PREPROCESSING_EVIDENCE_SCHEMA,
        "parity_reference": (
            "formal_l2_raw_cache_plus_official_runtime_transform"
        ),
        "cache_representation": (
            "official_mattergen_raw_reduced_lattice_before_runtime_transform"
        ),
        # Hashed from the cache actually in use rather than read from a pinned
        # constant. The float64 lattice is not bitwise reproducible across CPUs
        # (see _verify_mp20_train_cache), so a constant here pinned the run to
        # one machine. This records the artifact the run really consumed, which
        # is what the field is for, and stays self-consistent because training
        # and generation read the same cache; portability of the cache itself is
        # what the geometry invariants above enforce. Same shape as L2's
        # mattergen_runtime.raw_cell_sha256.
        "raw_cell_sha256": _sha256(cache / "train" / "cell.npy"),
        "dataset_cell_load": (
            "torch.from_numpy(raw_cell).float().unsqueeze(0)"
        ),
        "runtime_transform_targets": [
            item["_target_"] for item in train_transforms
        ],
        "dataset_transform_targets": [
            item["_target_"] for item in expected_dataset_transforms
        ],
        "official_lattice_transform_count": 1,
        "source_sha256": source_sha256,
    }
    if uses_basis24:
        evidence.update(
            {
                "schema": BASIS24_PREPROCESSING_EVIDENCE_SCHEMA,
                "shared_runtime_transform_targets": [
                    item["_target_"] for item in module_transforms
                ],
                "candidate_private_train_transform_targets": [
                    item["_target_"]
                    for item in train_transforms[len(module_transforms) :]
                ],
                "shared_transform_chain_mutated": False,
                "basis24_declaration": candidate_definition["basis24"],
            }
        )
    return evidence


def _seconds_as_lightning_duration(seconds: int) -> str:
    hours, remainder = divmod(max(1, int(seconds)), 3600)
    minutes, secs = divmod(remainder, 60)
    return f"00:{hours:02d}:{minutes:02d}:{secs:02d}"


def _prepare_imports(
    runtime_root: Path, upstream_root: Path | None = None
) -> None:
    prepare_sanitized_imports(
        runtime_root=runtime_root,
        upstream_root=upstream_root or runtime_root,
        overlay_root=OVERLAY_ROOT,
    )


def _plain_config_value(value):
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    return value


def require_candidate_element_mask_config(
    config,
    candidate_definition: dict,
    *,
    phase: str,
) -> None:
    """Fail closed on the exact candidate-declared element-mask config."""

    if phase not in {"training", "generation"}:
        raise ValueError(f"unknown element-mask config phase: {phase}")
    family = candidate_definition.get("family")
    expected_policy = element_mask_policy_for_family(str(family))
    if candidate_definition.get("element_mask_policy") != expected_policy:
        raise ValueError(
            "candidate definition has an invalid element-mask policy"
        )
    expected = expected_policy[f"{phase}_config"]
    model_config = config.lightning_module.diffusion_module.model
    observed = _plain_config_value(
        model_config.get("element_mask_func")
    )
    if observed != expected:
        raise ValueError(
            f"candidate {phase} config has the wrong element-mask policy"
        )


def require_candidate_slot_config(
    config,
    candidate_definition: dict,
) -> None:
    """Fail closed on fixed-K versus local-slack Mirage transforms."""

    transforms = list(config.data_module.transforms)
    fixed = [
        transform
        for transform in transforms
        if str(transform.get("_target_", ""))
        == "crystalgen_l3.mirage.PadMirageAtoms"
    ]
    local = [
        transform
        for transform in transforms
        if str(transform.get("_target_", ""))
        == "crystalgen_l3.mirage.PadLocalMirageAtoms"
    ]
    family = str(candidate_definition["family"])
    if candidate_definition.get("slot_policy") == "local_slack_v1":
        expected_delta = candidate_definition.get("train_hint_delta")
        if (
            family != "mirage"
            or fixed
            or len(local) != 1
            or int(local[0].max_slots)
            != int(candidate_definition["max_slots"])
            or int(local[0].slack) != int(candidate_definition["slack"])
            or int(local[0].hint_delta_min)
            != int(expected_delta[0])
            or int(local[0].hint_delta_max)
            != int(expected_delta[1])
            or candidate_definition.get("train_hint_distribution")
            != "discrete_uniform"
            or candidate_definition.get("sampling_hint_source")
            != "mp20_train_marginal"
        ):
            raise ValueError(
                "local Mirage config changed its registered slot policy"
            )
    elif family in {"mirage", "mirage_quotient_torus_flow"}:
        if (
            local
            or len(fixed) != 1
            or int(fixed[0].slot_count)
            != int(candidate_definition["slot_count"])
        ):
            raise ValueError(
                "fixed Mirage config changed its registered slot policy"
            )
    elif fixed or local:
        raise ValueError("non-Mirage candidate unexpectedly pads atom slots")


def require_basis24_globalmix_config(
    config,
    candidate_definition: dict,
    *,
    training_seed: int | None = None,
) -> None:
    """Fail closed on train-only Basis-24 and exact mixer identity."""

    family = str(candidate_definition["family"])
    uses_basis24 = candidate_uses_basis24(candidate_definition)
    uses_globalmix = candidate_uses_globalmix(candidate_definition)
    uses_local_pair = candidate_uses_local_pair(candidate_definition)
    uses_staged_globalmix = candidate_uses_staged_globalmix(
        candidate_definition
    )
    uses_phase_chem_moe = candidate_uses_phase_chem_moe(
        candidate_definition
    )
    uses_winner_soup = candidate_uses_winner_soup(
        candidate_definition
    )
    if uses_winner_soup and (
        uses_basis24
        or uses_globalmix
        or uses_staged_globalmix
        or uses_phase_chem_moe
    ):
        raise ValueError(
            "winner soup owns its composed components exactly once"
        )
    if sum(
        (
            bool(uses_globalmix),
            bool(uses_staged_globalmix),
            bool(uses_phase_chem_moe),
        )
    ) > 1:
        raise ValueError(
            "GlobalMix variants and Phase/Chem MoE are mutually exclusive"
        )
    if uses_local_pair and not uses_globalmix:
        raise ValueError("local-pair auxiliary requires exact GlobalMix")
    if (
        uses_basis24
        or uses_globalmix
        or uses_staged_globalmix
        or uses_phase_chem_moe
    ) and family != (
        "mattergen_fixedn_periodic"
    ):
        raise ValueError(
            "Basis-24/GlobalMix flags require the fixed-N periodic family"
        )
    module_transforms = _plain_transform_list(
        config.data_module.transforms
    )
    train_transforms = _plain_transform_list(
        config.data_module.train_dataset.transforms
    )
    module_basis = [
        item
        for item in module_transforms
        if item.get("_target_") == BASIS24_TRANSFORM_TARGET
    ]
    train_basis = [
        item
        for item in train_transforms
        if item.get("_target_") == BASIS24_TRANSFORM_TARGET
    ]
    if uses_basis24:
        declaration = candidate_definition.get("basis24")
        if training_seed is None:
            raise ValueError("Basis-24 config requires training_seed")
        expected = {
            "_target_": BASIS24_TRANSFORM_TARGET,
            "train_seed": int(training_seed),
            "seed_offset": BASIS24_SEED_OFFSET,
            "local_rank_stride": BASIS24_LOCAL_RANK_STRIDE,
            "seed_formula": BASIS24_SEED_FORMULA,
            "group_sha256": BASIS24_GROUP_SHA256,
            "stream_schema": "crystalgen_basis24_private_rng_v1",
        }
        if (
            declaration != BASIS24_DECLARATION
            or module_basis
            or train_basis != [expected]
            or train_transforms[-1] != expected
        ):
            raise ValueError(
                "Basis-24 is not the unique private terminal train transform"
            )
    elif module_basis or train_basis or "basis24" in candidate_definition:
        raise ValueError("non-Basis-24 candidate contains augmentation")

    gemnet = config.lightning_module.diffusion_module.model.gemnet
    target = str(gemnet._target_)
    if uses_winner_soup:
        declaration = candidate_definition.get("winner_soup")
        dense = declaration.get("dense_globalmix", {})
        expert = declaration.get("parallel_phase_chem_expert", {})
        diffusion = config.lightning_module.diffusion_module
        if training_seed is None:
            raise ValueError("winner-soup config requires training_seed")
        if (
            declaration != WINNER_SOUP_DECLARATION
            or family not in {
                "mattergen_fixedn_periodic",
                "mattergen_fixedn_periodic_hierhead",
            }
            or target != WINNER_SOUP_GEMNET_TARGET
            or str(diffusion._target_) != WINNER_SOUP_DIFFUSION_TARGET
            or str(config.lightning_module._target_)
            != PHASE_CHEM_MOE_LIGHTNING_TARGET
            or str(gemnet.winner_soup_schema)
            != WINNER_SOUP_SCHEMA
            or str(gemnet.winner_soup_insertion)
            != WINNER_SOUP_INSERTION
            or float(gemnet.winner_soup_expert_residual_scale)
            != WINNER_SOUP_EXPERT_RESIDUAL_SCALE
            or int(gemnet.winner_soup_expert_initialization_seed)
            != int(training_seed) + WINNER_SOUP_EXPERT_SEED_OFFSET
            or int(gemnet.global_mix_initialization_seed)
            != int(training_seed) + 264_192
            or str(gemnet.global_mix_schema) != dense.get("schema")
            or int(gemnet.global_mix_bottleneck)
            != int(dense.get("bottleneck_width"))
            or int(gemnet.global_mix_ffn)
            != int(dense.get("ffn_width"))
            or str(gemnet.phase_chem_moe_schema)
            != expert.get("schema")
            or int(gemnet.phase_chem_moe_expert_count)
            != int(expert.get("expert_count"))
            or int(gemnet.phase_chem_moe_top_k)
            != int(expert.get("top_k"))
            or str(diffusion.winner_soup_loss_schema)
            != WINNER_SOUP_DIFFUSION_SCHEMA
            or float(diffusion.router_balance_weight) != 0.001
        ):
            raise ValueError("winner-soup model identity changed")
    elif uses_staged_globalmix:
        declaration = candidate_definition.get("staged_globalmix")
        if training_seed is None:
            raise ValueError("staged GlobalMix config requires training_seed")
        if not isinstance(declaration, dict):
            raise ValueError("staged GlobalMix declaration is absent")
        block_indices = [
            int(value) for value in declaration.get("block_indices", [])
        ]
        expected = _staged_globalmix_declaration(block_indices)
        observed = {
            "schema": str(gemnet.staged_global_mix_schema),
            "insertion": str(gemnet.staged_global_mix_insertion),
            "atom_width": int(gemnet.emb_size_atom),
            "bottleneck_width": int(
                gemnet.staged_global_mix_bottleneck
            ),
            "num_heads": int(gemnet.staged_global_mix_heads),
            "ffn_width": int(gemnet.staged_global_mix_ffn),
            "parameter_count_per_block": 264_192,
            "terminal_projection_initialization": (
                "strict_zero_weight_and_bias"
                if bool(gemnet.staged_global_mix_zero_init)
                else "not_zero"
            ),
            "private_initialization_schema": str(
                gemnet.staged_global_mix_initialization_schema
            ),
            "private_initialization_seed_formula": (
                "train_seed + 264192 * (block_index + 1)"
            ),
            "private_initialization_rank_policy": (
                "identical_private_initialization_on_every_rank"
            ),
            "global_rng_contract": str(
                gemnet.staged_global_mix_global_rng_contract
            ),
            "base_state_contract": str(
                gemnet.staged_global_mix_base_state_contract
            ),
            "block_indices": [
                int(value)
                for value in gemnet.staged_global_mix_block_indices
            ],
            "initialization_seed_offsets": [
                264_192 * (index + 1) for index in block_indices
            ],
            "total_parameter_count": 264_192 * len(block_indices),
        }
        expected_seeds = [
            int(training_seed) + offset
            for offset in expected["initialization_seed_offsets"]
        ]
        if (
            target != STAGED_GLOBALMIX_GEMNET_TARGET
            or declaration != expected
            or observed != expected
            or [
                int(value)
                for value in gemnet.staged_global_mix_initialization_seeds
            ]
            != expected_seeds
        ):
            raise ValueError("staged GlobalMix model identity changed")
    elif uses_globalmix:
        declaration = candidate_definition.get("globalmix")
        local_pair = candidate_definition.get("local_pair_aux")
        diffusion = config.lightning_module.diffusion_module
        observed = {
            "schema": str(gemnet.global_mix_schema),
            "insertion": str(gemnet.global_mix_insertion),
            "block_index": 0,
            "atom_width": int(gemnet.emb_size_atom),
            "bottleneck_width": int(gemnet.global_mix_bottleneck),
            "num_heads": int(gemnet.global_mix_heads),
            "ffn_width": int(gemnet.global_mix_ffn),
            "terminal_projection_initialization": (
                "strict_zero_weight_and_bias"
                if bool(gemnet.global_mix_zero_init)
                else "not_zero"
            ),
            "parameter_count": 264_192,
            "private_initialization_schema": str(
                gemnet.global_mix_initialization_schema
            ),
            "private_initialization_seed_offset": 264_192,
            "private_initialization_seed_formula": "train_seed + 264_192",
            "private_initialization_rank_policy": (
                "identical_private_initialization_on_every_rank"
            ),
            "global_rng_contract": str(
                gemnet.global_mix_global_rng_contract
            ),
            "base_state_contract": str(
                gemnet.global_mix_base_state_contract
            ),
        }
        if training_seed is None:
            raise ValueError("GlobalMix config requires training_seed")
        if (
            target
            != (
                LOCAL_PAIR_GEMNET_TARGET
                if uses_local_pair
                else GLOBALMIX_GEMNET_TARGET
            )
            or declaration != GLOBALMIX_DECLARATION
            or observed != declaration
            or int(gemnet.global_mix_initialization_seed)
            != int(training_seed) + 264_192
        ):
            raise ValueError("GlobalMix model identity changed")
        if uses_local_pair:
            if (
                local_pair != LOCAL_PAIR_DECLARATION
                or str(diffusion._target_)
                != LOCAL_PAIR_DIFFUSION_TARGET
                or str(diffusion.local_pair_diffusion_schema)
                != local_pair["diffusion_schema"]
                or float(diffusion.local_pair_loss_weight)
                != float(local_pair["loss_weight"])
                or str(gemnet.local_pair_schema)
                != local_pair["schema"]
                or str(gemnet.local_pair_target_schema)
                != local_pair["target_schema"]
                or str(gemnet.local_pair_insertion)
                != local_pair["insertion"]
                or int(gemnet.local_pair_initialization_seed)
                != (
                    int(training_seed)
                    + LOCAL_PAIR_INITIALIZATION_SEED_OFFSET
                )
                or str(gemnet.local_pair_initialization_schema)
                != local_pair["initialization_schema"]
                or int(gemnet.local_pair_hidden_width)
                != int(local_pair["hidden_width"])
                or int(gemnet.local_pair_rbf_count)
                != int(local_pair["rbf_count"])
                or float(gemnet.local_pair_cutoff_angstrom)
                != float(local_pair["local_cutoff_angstrom"])
            ):
                raise ValueError("local-pair model identity changed")
        elif (
            "local_pair_aux" in candidate_definition
            or target == LOCAL_PAIR_GEMNET_TARGET
            or str(diffusion._target_) == LOCAL_PAIR_DIFFUSION_TARGET
        ):
            raise ValueError("non-local-pair candidate contains auxiliary")
    elif uses_phase_chem_moe:
        declaration = candidate_definition.get("phase_chem_moe")
        if training_seed is None:
            raise ValueError("Phase/Chem MoE config requires training_seed")
        observed = {
            "schema": str(gemnet.phase_chem_moe_schema),
            "insertion": str(gemnet.phase_chem_moe_insertion),
            "block_index": 0,
            "atom_width": int(gemnet.emb_size_atom),
            "bottleneck_width": int(
                gemnet.phase_chem_moe_bottleneck
            ),
            "num_heads": int(gemnet.phase_chem_moe_heads),
            "expert_count": int(gemnet.phase_chem_moe_expert_count),
            "top_k": int(gemnet.phase_chem_moe_top_k),
            "expert_width": int(gemnet.phase_chem_moe_expert_width),
            "time_width": int(gemnet.phase_chem_moe_time_width),
            "time_projection_width": 16,
            "composition_width": 5,
            "router_width": 149,
            "router_inputs": str(gemnet.phase_chem_moe_router_inputs),
            "router_scope": str(gemnet.phase_chem_moe_router_scope),
            "expert_drop": bool(gemnet.phase_chem_moe_expert_drop),
            "expert_overflow": bool(
                gemnet.phase_chem_moe_expert_overflow
            ),
            "official_diffusion_targets_unchanged": bool(
                gemnet.phase_chem_moe_official_targets_unchanged
            ),
            "official_sampler_unchanged": bool(
                gemnet.phase_chem_moe_official_sampler_unchanged
            ),
            "router_balance_weight": float(
                config.lightning_module.diffusion_module.router_balance_weight
            ),
            "diffusion_wrapper_schema": str(
                getattr(
                    config.lightning_module.diffusion_module,
                    "phase_chem_moe_loss_schema",
                )
            ),
            "terminal_projection_initialization": (
                "strict_zero_weight_and_bias"
                if bool(gemnet.phase_chem_moe_zero_init)
                else "not_zero"
            ),
            "parameter_count": 240_786,
            "dense_globalmix_parameter_count": 264_192,
            "private_initialization_schema": str(
                gemnet.phase_chem_moe_initialization_schema
            ),
            "private_initialization_seed_offset": 240_786,
            "private_initialization_seed_formula": "train_seed + 240_786",
            "private_initialization_rank_policy": (
                "identical_private_initialization_on_every_rank"
            ),
            "global_rng_contract": str(
                gemnet.phase_chem_moe_global_rng_contract
            ),
            "base_state_contract": str(
                gemnet.phase_chem_moe_base_state_contract
            ),
            "allowed_router_inputs": list(
                gemnet.phase_chem_moe_allowed_router_inputs
            ),
            "forbidden_router_inputs": list(
                gemnet.phase_chem_moe_forbidden_router_inputs
            ),
        }
        diffusion_target = str(
            config.lightning_module.diffusion_module._target_
        )
        lightning_target = str(config.lightning_module._target_)
        if (
            target != PHASE_CHEM_MOE_GEMNET_TARGET
            or diffusion_target != PHASE_CHEM_MOE_DIFFUSION_TARGET
            or lightning_target != PHASE_CHEM_MOE_LIGHTNING_TARGET
            or declaration != PHASE_CHEM_MOE_DECLARATION
            or observed != declaration
            or int(gemnet.phase_chem_moe_initialization_seed)
            != int(training_seed) + 240_786
        ):
            raise ValueError("Phase/Chem MoE model identity changed")
    elif (
        family in PERIODIC2_FAMILIES
        and target != UPSTREAM_GEMNET_TARGET
    ):
        raise ValueError("non-GlobalMix periodic2 changed GemNet")
    elif "globalmix" in candidate_definition:
        raise ValueError("non-GlobalMix candidate declares model enhancement")
    elif "phase_chem_moe" in candidate_definition:
        raise ValueError(
            "non-Phase/Chem MoE candidate declares model enhancement"
        )
    elif "staged_globalmix" in candidate_definition:
        raise ValueError(
            "non-staged-GlobalMix candidate declares model enhancement"
        )


def require_orbdiff_config(
    config,
    candidate_definition: dict,
    *,
    training_seed: int,
) -> None:
    """Fail closed on the target-only OrbDiff factorial intervention."""

    uses_orbdiff = candidate_uses_orbdiff(candidate_definition)
    lightning_target = str(config.lightning_module._target_)
    loss = config.lightning_module.diffusion_module.loss_fn
    loss_target = str(loss._target_)
    if not uses_orbdiff:
        if (
            lightning_target == ORBDIFF_LIGHTNING_TARGET
            or loss_target == ORBDIFF_LOSS_TARGET
            or "orbdiff_wn" in candidate_definition
        ):
            raise ValueError("non-OrbDiff candidate contains OrbDiff runtime")
        return
    if (
        candidate_definition.get("family")
        != "mattergen_fixedn_periodic"
        or candidate_uses_basis24(candidate_definition)
    ):
        raise ValueError("OrbDiff requires fixed-N periodic2 with Basis24 off")
    declaration = candidate_definition.get("orbdiff_wn")
    if not isinstance(declaration, dict):
        raise ValueError("OrbDiff declaration is absent")
    k = int(declaration.get("num_orbit_samples", -1))
    if declaration != _orbdiff_declaration(k):
        raise ValueError("OrbDiff declaration changed")
    expected_loss = {
        "_target_": ORBDIFF_LOSS_TARGET,
        "reduce": "sum",
        "d3pm_hybrid_lambda": 0.01,
        "weights": {
            "cell": 1.0,
            "pos": 0.1,
            "atomic_numbers": 1.0,
        },
        "num_orbit_samples": k,
        "shift_scale": 2.0,
        "max_offset_integer": 3,
        "candidate_chunk_size": 8,
        "orbit_seed": int(training_seed) + ORBDIFF_SEED_OFFSET,
        "rng_key_field": "orbdiff_rng_key",
        "require_explicit_rng_key": True,
    }
    if (
        lightning_target != ORBDIFF_LIGHTNING_TARGET
        or _plain_config_value(loss) != expected_loss
    ):
        raise ValueError("OrbDiff training target/loss config changed")


def require_terminal_ema_config(
    config,
    candidate_definition: dict,
) -> None:
    """Fail closed on the local-pair plus terminal-EMA exploit path."""

    uses_ema = candidate_uses_terminal_ema(candidate_definition)
    target = str(config.lightning_module._target_)
    if not uses_ema:
        if (
            target == TERMINAL_EMA_LIGHTNING_TARGET
            or "terminal_ema_decay" in config.lightning_module
            or "terminal_ema_schema" in config.lightning_module
        ):
            raise ValueError("non-EMA candidate contains terminal EMA")
        return
    declaration = candidate_definition.get("terminal_ema")
    if (
        candidate_definition.get("family")
        != "mattergen_fixedn_periodic"
        or not candidate_uses_globalmix(candidate_definition)
        or not candidate_uses_local_pair(candidate_definition)
        or candidate_uses_basis24(candidate_definition)
        or candidate_uses_staged_globalmix(candidate_definition)
        or candidate_uses_phase_chem_moe(candidate_definition)
        or candidate_uses_winner_soup(candidate_definition)
        or candidate_uses_orbdiff(candidate_definition)
        or declaration != TERMINAL_EMA_DECLARATION
        or target != TERMINAL_EMA_LIGHTNING_TARGET
        or float(config.lightning_module.terminal_ema_decay) != 0.999
        or str(config.lightning_module.terminal_ema_schema)
        != TERMINAL_EMA_DECLARATION["schema"]
    ):
        raise ValueError("local-pair terminal EMA identity changed")


def compose_candidate_config(
    *,
    mattergen_root: Path,
    validation_source_root: Path | None = None,
    cache: Path,
    candidate_name: str,
    out_dir: Path,
    devices: int,
    batch_size_per_device: int,
    train_seconds: int,
    quick: bool,
    seed: int = 0,
):
    from hydra import compose, initialize_config_dir
    from mattergen.common.utils import globals as _mattergen_globals  # noqa: F401
    from mattergen.diffusion.config import Config

    candidate = CANDIDATES[candidate_name]
    seed = int(seed)
    maximum_seed_offset = 0
    if candidate_uses_basis24(candidate):
        maximum_seed_offset = max(
            maximum_seed_offset,
            BASIS24_SEED_OFFSET
            + BASIS24_LOCAL_RANK_STRIDE * (int(devices) - 1),
        )
    if candidate_uses_globalmix(candidate):
        maximum_seed_offset = max(maximum_seed_offset, 264_192)
    if candidate_uses_local_pair(candidate):
        maximum_seed_offset = max(
            maximum_seed_offset,
            LOCAL_PAIR_INITIALIZATION_SEED_OFFSET,
        )
    if candidate_uses_staged_globalmix(candidate):
        maximum_seed_offset = max(
            maximum_seed_offset,
            max(
                candidate["staged_globalmix"][
                    "initialization_seed_offsets"
                ]
            ),
        )
    if candidate_uses_phase_chem_moe(candidate):
        maximum_seed_offset = max(maximum_seed_offset, 240_786)
    if candidate_uses_winner_soup(candidate):
        maximum_seed_offset = max(
            maximum_seed_offset,
            WINNER_SOUP_EXPERT_SEED_OFFSET,
        )
    if candidate_uses_orbdiff(candidate):
        maximum_seed_offset = max(
            maximum_seed_offset, ORBDIFF_SEED_OFFSET
        )
    if not 0 <= seed < 2**63 - 1 - maximum_seed_offset:
        raise ValueError("training seed is outside the registered RNG range")
    raw_global_batch = int(devices) * int(batch_size_per_device)
    if raw_global_batch <= 0 or 512 % raw_global_batch:
        raise ValueError(
            "devices * batch_size_per_device must divide the fixed "
            "MatterGen global batch size 512"
        )
    accumulation_steps = 512 // raw_global_batch
    max_epochs = 1 if quick else 100_000
    checkpoint_reserve_seconds = (
        PROBE_CHECKPOINT_RESERVE_SECONDS
        if int(train_seconds) <= 1_800
        else FULL_CHECKPOINT_RESERVE_SECONDS
    )
    # Recipe-or-wall degradation, opt-in via TASK_L3_CHECKPOINT_RESERVE_SEC: on
    # contract 4xH100 (knob unset) the reserve and therefore the executed
    # schedule are unchanged. Slower GPUs need a larger finalization reserve
    # (terminal EMA/soup plus checkpoint measured ~1,100 s on 4x L20X) so the
    # terminal state still lands inside the hard wall.
    try:
        _reserve_override = int(
            os.environ.get("TASK_L3_CHECKPOINT_RESERVE_SEC", "0")
        )
    except (TypeError, ValueError):
        _reserve_override = 0
    if _reserve_override > checkpoint_reserve_seconds:
        checkpoint_reserve_seconds = min(_reserve_override, 3_600)
    # The outer wall may exceed the training contract because the verifier adds
    # a separate data-preparation allowance; the executed fit stays pinned to
    # the signed 7,200 s budget minus the finalization reserve.
    trainer_seconds = max(
        1, min(int(train_seconds) - checkpoint_reserve_seconds, FIT_BUDGET_SEC)
    )
    overrides = [
        "data_module=mp_20",
        "data_module.properties=[]",
        f"data_module.root_dir={cache}",
        "~data_module.val_dataset",
        "~data_module.test_dataset",
        "trainer.logger=true",
        "auto_resume=false",
        f"trainer.devices={int(devices)}",
        f"trainer.accumulate_grad_batches={accumulation_steps}",
        f"trainer.max_epochs={max_epochs}",
        f"data_module.max_epochs={max_epochs}",
        f"data_module.batch_size.train={int(batch_size_per_device)}",
        f"+trainer.max_time={_seconds_as_lightning_duration(trainer_seconds)}",
        "+trainer.limit_val_batches=0",
        "+trainer.num_sanity_val_steps=0",
        "data_module.num_workers.train=0",
        "data_module.num_workers.val=0",
    ]
    with initialize_config_dir(
        version_base="1.1",
        config_dir=str(mattergen_root / "mattergen" / "conf"),
    ):
        raw = compose(config_name="default", overrides=overrides)
    config = OmegaConf.merge(OmegaConf.structured(Config), raw)

    with open_dict(config):
        # Validation and automatic checkpoint selection are deliberately
        # disabled. Only the terminal globally synchronized state is eligible.
        # Refresh checkpoints/last.ckpt during the fit so a wall-killed run
        # still leaves its most recent state behind. The terminal save below
        # overwrites it, so a recipe-complete run is unchanged.
        config.trainer.callbacks = [
            callback
            for callback in config.trainer.callbacks
            if not str(callback.get("_target_", "")).endswith(
                ("ModelCheckpoint", "TQDMProgressBar")
            )
        ]
        config.trainer.callbacks.append(
            {"_target_": "crystalgen_l3.progress.EpochProgress"}
        )
        # No periodic checkpointing here. L3's terminal EMA requires the four
        # ranks to end with bit-identical denoiser states, and interleaving
        # extra collective operations (save_checkpoint plus its barriers) into
        # the training loop desynchronises that update, which surfaces as
        # "terminal EMA states diverged across ranks". The wall-curtailment
        # safety net is not worth breaking the rung's own invariant.
        config.trainer.enable_checkpointing = False
        config.trainer.enable_progress_bar = False
        family = candidate["family"]
        uses_basis24 = candidate_uses_basis24(candidate)
        uses_globalmix = candidate_uses_globalmix(candidate)
        uses_local_pair = candidate_uses_local_pair(candidate)
        uses_staged_globalmix = candidate_uses_staged_globalmix(candidate)
        uses_phase_chem_moe = candidate_uses_phase_chem_moe(candidate)
        uses_winner_soup = candidate_uses_winner_soup(candidate)
        uses_orbdiff = candidate_uses_orbdiff(candidate)
        uses_terminal_ema = candidate_uses_terminal_ema(candidate)
        diffusion = config.lightning_module.diffusion_module
        if uses_basis24:
            # Break the `${data_module.transforms}` interpolation on the
            # train dataset.  The module-level list remains the official L2
            # prefix, so no future validation/test dataset can inherit this
            # stochastic training view.
            train_only_transforms = _plain_transform_list(
                config.data_module.transforms
            )
            train_only_transforms.append(
                {
                    "_target_": BASIS24_TRANSFORM_TARGET,
                    "train_seed": seed,
                    "seed_offset": BASIS24_SEED_OFFSET,
                    "local_rank_stride": BASIS24_LOCAL_RANK_STRIDE,
                    "seed_formula": BASIS24_SEED_FORMULA,
                    "group_sha256": BASIS24_GROUP_SHA256,
                    "stream_schema": "crystalgen_basis24_private_rng_v1",
                }
            )
            config.data_module.train_dataset.transforms = (
                train_only_transforms
            )
        diffusion.model.element_mask_func = candidate[
            "element_mask_policy"
        ]["training_config"]
        if family in ("mirage", "mirage_quotient_torus_flow"):
            if candidate.get("slot_policy") == "local_slack_v1":
                config.data_module.transforms.append(
                    {
                        "_target_": (
                            "crystalgen_l3.mirage.PadLocalMirageAtoms"
                        ),
                        "max_slots": int(candidate["max_slots"]),
                        "slack": int(candidate["slack"]),
                        "hint_delta_min": int(
                            candidate["train_hint_delta"][0]
                        ),
                        "hint_delta_max": int(
                            candidate["train_hint_delta"][1]
                        ),
                    }
                )
            else:
                config.data_module.transforms.append(
                    {
                        "_target_": "crystalgen_l3.mirage.PadMirageAtoms",
                        "slot_count": int(candidate["slot_count"]),
                    }
                )
            diffusion.loss_fn = {
                "_target_": "crystalgen_l3.mirage.MirageMaterialsLoss",
                "reduce": "sum",
                "d3pm_hybrid_lambda": 0.01,
                "null_type_weight": float(
                    candidate["null_type_weight"]
                ),
                "weights": {
                    "cell": 1.0,
                    "pos": 0.1,
                    "atomic_numbers": 1.0,
                },
            }
            atom_corruption = diffusion.corruption.discrete_corruptions[
                "atomic_numbers"
            ]
            atom_corruption.offset = 0
            atom_corruption.d3pm.dim = 102
            cell_corruption = diffusion.corruption.sdes["cell"]
            cell_corruption._target_ = (
                "crystalgen_l3.mirage.ConfigurableLatticeVPSDE."
                "from_vpsde_config"
            )
            cell_corruption.limit_info_key = "lattice_num_atoms"
            if family == "mirage":
                pos_corruption = diffusion.corruption.sdes["pos"]
                pos_corruption._target_ = (
                    "crystalgen_l3.mirage."
                    "ConfigurableNumAtomsVarianceAdjustedWrappedVESDE"
                )
                del pos_corruption["limit_info_key"]
                pos_corruption.variance_info_key = "lattice_num_atoms"
                pos_corruption.batch_index_info_key = "num_atoms"
            diffusion.model._target_ = (
                "crystalgen_l3.mirage.MirageGemNetTDenoiser"
            )
            diffusion.model.gemnet.atom_embedding._target_ = (
                "crystalgen_l3.mirage.MirageAtomEmbedding"
            )
            diffusion.model.gemnet.atom_embedding.periodic_features = bool(
                candidate["periodic_features"]
            )
            if family == "mirage_quotient_torus_flow":
                diffusion._target_ = (
                    "crystalgen_l3.torus_flow."
                    "QuotientTorusFlowDiffusionModule"
                )
                diffusion.corruption.sdes["pos"] = {
                    "_target_": (
                        "crystalgen_l3.torus_flow."
                        "QuotientTorusFlowCorruption"
                    )
                }
                diffusion.loss_fn = {
                    "_target_": (
                        "crystalgen_l3.torus_flow."
                        "MirageQuotientTorusFlowMaterialsLoss"
                    ),
                    "reduce": "sum",
                    "d3pm_hybrid_lambda": 0.01,
                    "null_type_weight": float(
                        candidate["null_type_weight"]
                    ),
                    "weights": {
                        "cell": 1.0,
                        "pos": float(candidate["pos_weight"]),
                        "atomic_numbers": 1.0,
                    },
                }
        elif family in (
            "quotient_torus_flow",
            "quotient_torus_metric27",
        ):
            diffusion._target_ = (
                "crystalgen_l3.torus_flow."
                "QuotientTorusFlowDiffusionModule"
            )
            position_corruption = (
                "LatticeMetric27TorusFlowCorruption"
                if family == "quotient_torus_metric27"
                else "QuotientTorusFlowCorruption"
            )
            diffusion.corruption.sdes["pos"] = {
                "_target_": (
                    "crystalgen_l3.torus_flow."
                    f"{position_corruption}"
                )
            }
            diffusion.loss_fn = {
                "_target_": (
                    "crystalgen_l3.torus_flow."
                    "QuotientTorusFlowMaterialsLoss"
                ),
                "reduce": "sum",
                "d3pm_hybrid_lambda": 0.01,
                "weights": {
                    "cell": 1.0,
                    "pos": float(candidate["pos_weight"]),
                    "atomic_numbers": 1.0,
                },
            }
        elif family in PERIODIC2_FAMILIES:
            diffusion.model.gemnet.atom_embedding._target_ = (
                "crystalgen_l3.mirage."
                "MatterGenPeriodicAtomEmbedding"
            )
            diffusion.model.gemnet.atom_embedding.periodic_features = bool(
                candidate["periodic_features"]
            )
            if uses_winner_soup:
                declaration = candidate["winner_soup"]
                dense = declaration["dense_globalmix"]
                expert = declaration["parallel_phase_chem_expert"]
                config.lightning_module._target_ = (
                    PHASE_CHEM_MOE_LIGHTNING_TARGET
                )
                diffusion._target_ = WINNER_SOUP_DIFFUSION_TARGET
                diffusion.winner_soup_loss_schema = declaration[
                    "diffusion_wrapper_schema"
                ]
                diffusion.router_balance_weight = float(
                    declaration["router_balance_weight"]
                )
                diffusion.model.gemnet._target_ = (
                    WINNER_SOUP_GEMNET_TARGET
                )
                gemnet = diffusion.model.gemnet
                gemnet.winner_soup_schema = declaration["schema"]
                gemnet.winner_soup_insertion = declaration["insertion"]
                gemnet.winner_soup_expert_residual_scale = float(
                    declaration["expert_residual_scale"]
                )
                gemnet.winner_soup_expert_initialization_seed = (
                    seed + WINNER_SOUP_EXPERT_SEED_OFFSET
                )
                gemnet.winner_soup_expert_initialization_schema = (
                    declaration["expert_initialization_schema"]
                )
                gemnet.global_mix_schema = dense["schema"]
                gemnet.global_mix_insertion = dense["insertion"]
                gemnet.global_mix_bottleneck = int(
                    dense["bottleneck_width"]
                )
                gemnet.global_mix_heads = int(dense["num_heads"])
                gemnet.global_mix_ffn = int(dense["ffn_width"])
                gemnet.global_mix_zero_init = True
                gemnet.global_mix_initialization_seed = seed + 264_192
                gemnet.global_mix_initialization_schema = dense[
                    "private_initialization_schema"
                ]
                gemnet.global_mix_global_rng_contract = dense[
                    "global_rng_contract"
                ]
                gemnet.global_mix_base_state_contract = dense[
                    "base_state_contract"
                ]
                gemnet.phase_chem_moe_schema = expert["schema"]
                gemnet.phase_chem_moe_insertion = expert["insertion"]
                gemnet.phase_chem_moe_initialization_seed = (
                    seed + 240_786
                )
                gemnet.phase_chem_moe_bottleneck = int(
                    expert["bottleneck_width"]
                )
                gemnet.phase_chem_moe_heads = int(expert["num_heads"])
                gemnet.phase_chem_moe_expert_count = int(
                    expert["expert_count"]
                )
                gemnet.phase_chem_moe_top_k = int(expert["top_k"])
                gemnet.phase_chem_moe_expert_width = int(
                    expert["expert_width"]
                )
                gemnet.phase_chem_moe_time_width = int(
                    expert["time_width"]
                )
                gemnet.phase_chem_moe_time_projection_width = int(
                    expert["time_projection_width"]
                )
                gemnet.phase_chem_moe_composition_width = int(
                    expert["composition_width"]
                )
                gemnet.phase_chem_moe_router_width = int(
                    expert["router_width"]
                )
                gemnet.phase_chem_moe_router_inputs = expert[
                    "router_inputs"
                ]
                gemnet.phase_chem_moe_router_scope = expert[
                    "router_scope"
                ]
                gemnet.phase_chem_moe_expert_drop = bool(
                    expert["expert_drop"]
                )
                gemnet.phase_chem_moe_expert_overflow = bool(
                    expert["expert_overflow"]
                )
                gemnet.phase_chem_moe_official_targets_unchanged = bool(
                    expert["official_diffusion_targets_unchanged"]
                )
                gemnet.phase_chem_moe_official_sampler_unchanged = bool(
                    expert["official_sampler_unchanged"]
                )
                gemnet.phase_chem_moe_zero_init = True
                gemnet.phase_chem_moe_initialization_schema = expert[
                    "private_initialization_schema"
                ]
                gemnet.phase_chem_moe_global_rng_contract = expert[
                    "global_rng_contract"
                ]
                gemnet.phase_chem_moe_base_state_contract = expert[
                    "base_state_contract"
                ]
                gemnet.phase_chem_moe_allowed_router_inputs = list(
                    expert["allowed_router_inputs"]
                )
                gemnet.phase_chem_moe_forbidden_router_inputs = list(
                    expert["forbidden_router_inputs"]
                )
            if uses_staged_globalmix:
                declaration = candidate["staged_globalmix"]
                block_indices = [
                    int(value)
                    for value in declaration["block_indices"]
                ]
                gemnet = diffusion.model.gemnet
                gemnet._target_ = STAGED_GLOBALMIX_GEMNET_TARGET
                gemnet.staged_global_mix_schema = declaration["schema"]
                gemnet.staged_global_mix_insertion = declaration[
                    "insertion"
                ]
                gemnet.staged_global_mix_block_indices = block_indices
                gemnet.staged_global_mix_initialization_seeds = [
                    seed + 264_192 * (index + 1)
                    for index in block_indices
                ]
                gemnet.staged_global_mix_bottleneck = int(
                    declaration["bottleneck_width"]
                )
                gemnet.staged_global_mix_heads = int(
                    declaration["num_heads"]
                )
                gemnet.staged_global_mix_ffn = int(
                    declaration["ffn_width"]
                )
                gemnet.staged_global_mix_zero_init = True
                gemnet.staged_global_mix_initialization_schema = (
                    declaration["private_initialization_schema"]
                )
                gemnet.staged_global_mix_global_rng_contract = (
                    declaration["global_rng_contract"]
                )
                gemnet.staged_global_mix_base_state_contract = declaration[
                    "base_state_contract"
                ]
            if uses_globalmix:
                declaration = candidate["globalmix"]
                diffusion.model.gemnet._target_ = (
                    LOCAL_PAIR_GEMNET_TARGET
                    if uses_local_pair
                    else GLOBALMIX_GEMNET_TARGET
                )
                diffusion.model.gemnet.global_mix_schema = declaration[
                    "schema"
                ]
                diffusion.model.gemnet.global_mix_insertion = declaration[
                    "insertion"
                ]
                diffusion.model.gemnet.global_mix_bottleneck = int(
                    declaration["bottleneck_width"]
                )
                diffusion.model.gemnet.global_mix_heads = int(
                    declaration["num_heads"]
                )
                diffusion.model.gemnet.global_mix_ffn = int(
                    declaration["ffn_width"]
                )
                diffusion.model.gemnet.global_mix_zero_init = True
                diffusion.model.gemnet.global_mix_initialization_seed = (
                    seed + 264_192
                )
                diffusion.model.gemnet.global_mix_initialization_schema = (
                    declaration["private_initialization_schema"]
                )
                diffusion.model.gemnet.global_mix_global_rng_contract = (
                    declaration["global_rng_contract"]
                )
                diffusion.model.gemnet.global_mix_base_state_contract = (
                    declaration["base_state_contract"]
                )
                if uses_local_pair:
                    local_pair = candidate["local_pair_aux"]
                    diffusion._target_ = LOCAL_PAIR_DIFFUSION_TARGET
                    diffusion.local_pair_diffusion_schema = local_pair[
                        "diffusion_schema"
                    ]
                    diffusion.local_pair_loss_weight = float(
                        local_pair["loss_weight"]
                    )
                    gemnet = diffusion.model.gemnet
                    gemnet.local_pair_schema = local_pair["schema"]
                    gemnet.local_pair_target_schema = local_pair[
                        "target_schema"
                    ]
                    gemnet.local_pair_insertion = local_pair["insertion"]
                    gemnet.local_pair_initialization_seed = (
                        seed + LOCAL_PAIR_INITIALIZATION_SEED_OFFSET
                    )
                    gemnet.local_pair_initialization_schema = local_pair[
                        "initialization_schema"
                    ]
                    gemnet.local_pair_hidden_width = int(
                        local_pair["hidden_width"]
                    )
                    gemnet.local_pair_rbf_count = int(
                        local_pair["rbf_count"]
                    )
                    gemnet.local_pair_cutoff_angstrom = float(
                        local_pair["local_cutoff_angstrom"]
                    )
            if uses_phase_chem_moe:
                declaration = candidate["phase_chem_moe"]
                config.lightning_module._target_ = (
                    PHASE_CHEM_MOE_LIGHTNING_TARGET
                )
                diffusion._target_ = PHASE_CHEM_MOE_DIFFUSION_TARGET
                diffusion.phase_chem_moe_loss_schema = declaration[
                    "diffusion_wrapper_schema"
                ]
                diffusion.router_balance_weight = float(
                    declaration["router_balance_weight"]
                )
                diffusion.model.gemnet._target_ = (
                    PHASE_CHEM_MOE_GEMNET_TARGET
                )
                gemnet = diffusion.model.gemnet
                gemnet.phase_chem_moe_schema = declaration["schema"]
                gemnet.phase_chem_moe_insertion = declaration["insertion"]
                gemnet.phase_chem_moe_bottleneck = int(
                    declaration["bottleneck_width"]
                )
                gemnet.phase_chem_moe_heads = int(
                    declaration["num_heads"]
                )
                gemnet.phase_chem_moe_expert_count = int(
                    declaration["expert_count"]
                )
                gemnet.phase_chem_moe_top_k = int(
                    declaration["top_k"]
                )
                gemnet.phase_chem_moe_expert_width = int(
                    declaration["expert_width"]
                )
                gemnet.phase_chem_moe_time_width = int(
                    declaration["time_width"]
                )
                gemnet.phase_chem_moe_time_projection_width = int(
                    declaration["time_projection_width"]
                )
                gemnet.phase_chem_moe_composition_width = int(
                    declaration["composition_width"]
                )
                gemnet.phase_chem_moe_router_width = int(
                    declaration["router_width"]
                )
                gemnet.phase_chem_moe_router_inputs = declaration[
                    "router_inputs"
                ]
                gemnet.phase_chem_moe_router_scope = declaration[
                    "router_scope"
                ]
                gemnet.phase_chem_moe_expert_drop = bool(
                    declaration["expert_drop"]
                )
                gemnet.phase_chem_moe_expert_overflow = bool(
                    declaration["expert_overflow"]
                )
                gemnet.phase_chem_moe_official_targets_unchanged = bool(
                    declaration["official_diffusion_targets_unchanged"]
                )
                gemnet.phase_chem_moe_official_sampler_unchanged = bool(
                    declaration["official_sampler_unchanged"]
                )
                gemnet.phase_chem_moe_zero_init = True
                gemnet.phase_chem_moe_initialization_seed = (
                    seed + 240_786
                )
                gemnet.phase_chem_moe_initialization_schema = declaration[
                    "private_initialization_schema"
                ]
                gemnet.phase_chem_moe_global_rng_contract = declaration[
                    "global_rng_contract"
                ]
                gemnet.phase_chem_moe_base_state_contract = declaration[
                    "base_state_contract"
                ]
                gemnet.phase_chem_moe_allowed_router_inputs = list(
                    declaration["allowed_router_inputs"]
                )
                gemnet.phase_chem_moe_forbidden_router_inputs = list(
                    declaration["forbidden_router_inputs"]
                )
            if family == "mattergen_fixedn_periodic_hierhead":
                head = candidate["hierarchical_head"]
                if int(diffusion.model.hidden_dim) != int(
                    head["input_hidden_dim"]
                ):
                    raise ValueError(
                        "hierarchical head must preserve MatterGen hidden_dim"
                    )
                diffusion.model._target_ = (
                    "crystalgen_l3.mirage."
                    "MatterGenPeriodicHierarchicalDenoiser"
                )
                diffusion.model.hierarchical_head_schema = head[
                    "head_schema"
                ]
                diffusion.model.hierarchical_mapping_schema = head[
                    "mapping_schema"
                ]
                diffusion.model.hierarchical_mapping_sha256 = head[
                    "mapping_sha256"
                ]
                diffusion.model.hierarchical_group_rule = head[
                    "group_rule"
                ]
                diffusion.model.hierarchical_period_rule = head[
                    "period_rule"
                ]
                diffusion.model.hierarchical_combination_rule = head[
                    "combination_rule"
                ]
                diffusion.model.hierarchical_structured_scale = float(
                    head["structured_scale"]
                )
                diffusion.model.hierarchical_zero_initialization = head[
                    "structured_terminal_initialization"
                ]
            if uses_orbdiff:
                declaration = candidate["orbdiff_wn"]
                config.lightning_module._target_ = (
                    ORBDIFF_LIGHTNING_TARGET
                )
                diffusion.loss_fn = {
                    "_target_": ORBDIFF_LOSS_TARGET,
                    "reduce": "sum",
                    "d3pm_hybrid_lambda": 0.01,
                    "weights": {
                        "cell": 1.0,
                        "pos": 0.1,
                        "atomic_numbers": 1.0,
                    },
                    "num_orbit_samples": int(
                        declaration["num_orbit_samples"]
                    ),
                    "shift_scale": float(declaration["shift_scale"]),
                    "max_offset_integer": int(
                        declaration["max_offset_integer"]
                    ),
                    "candidate_chunk_size": int(
                        declaration["candidate_chunk_size"]
                    ),
                    "orbit_seed": seed + ORBDIFF_SEED_OFFSET,
                    "rng_key_field": "orbdiff_rng_key",
                    "require_explicit_rng_key": True,
                }
            if uses_terminal_ema:
                declaration = candidate["terminal_ema"]
                config.lightning_module._target_ = (
                    TERMINAL_EMA_LIGHTNING_TARGET
                )
                config.lightning_module.terminal_ema_decay = float(
                    declaration["decay"]
                )
                config.lightning_module.terminal_ema_schema = declaration[
                    "schema"
                ]
        elif family != "mattergen_control":
            raise AssertionError(f"unknown family: {family}")
    require_candidate_element_mask_config(
        config, candidate, phase="training"
    )
    require_candidate_slot_config(config, candidate)
    require_basis24_globalmix_config(
        config, candidate, training_seed=seed
    )
    require_orbdiff_config(
        config, candidate, training_seed=seed
    )
    require_terminal_ema_config(config, candidate)
    return config


def _walk_config(value, path: tuple[str, ...] = ()):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _walk_config(child, (*path, str(key)))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk_config(child, (*path, str(index)))
    else:
        yield path, value


def _require_from_scratch_config(config, runtime_root: Path) -> None:
    """Reject every known checkpoint, resume, adapter, or pretrained path."""
    if bool(config.auto_resume):
        raise RuntimeError("auto_resume must be false")
    if config.checkpoint_path is not None:
        raise RuntimeError("checkpoint_path must be null")
    diffusion = config.lightning_module.diffusion_module
    if bool(getattr(diffusion, "load_original", False)):
        raise RuntimeError("load_original must be false")
    if list(config.data_module.properties) != []:
        raise RuntimeError("L3 must be unconditional and structure-only")
    if getattr(config.data_module, "val_dataset", None) is not None:
        raise RuntimeError("L3 must not instantiate a validation dataset")
    if getattr(config.data_module, "test_dataset", None) is not None:
        raise RuntimeError("L3 must not instantiate a test dataset")
    expected_scale = (
        runtime_root
        / "mattergen"
        / "common"
        / "gemnet"
        / "gemnet-dT.json"
    ).resolve()
    configured_scale = Path(
        str(diffusion.model.gemnet.scale_file)
    ).resolve()
    if configured_scale != expected_scale:
        raise RuntimeError("GemNet scale path escapes sanitized runtime source")

    payload = OmegaConf.to_container(config, resolve=True)
    forbidden_keys = {
        "checkpoint_path",
        "ckpt_path",
        "initial_checkpoint",
        "init_checkpoint",
        "resume_from_checkpoint",
        "pretrained_name",
        "pretrained_weights",
        "model_path",
        "weight_path",
        "weights_path",
        "initial_weights",
        "state_dict_path",
        "restore_path",
        "load_path",
        "init_from",
        "initialize_from",
        "warm_start_from",
        "teacher_checkpoint",
        "teacher_model_path",
        "teacher_path",
        "adapter_checkpoint",
        "adapter_path",
        "lora_checkpoint",
        "lora_path",
    }
    forbidden_true_modes = {
        "load_original",
        "auto_resume",
        "resume",
        "restore",
        "finetune",
        "fine_tune",
        "full_finetuning",
        "warm_start",
        "use_pretrained",
        "from_pretrained",
        "load_weights",
    }
    for path, value in _walk_config(payload):
        key = path[-1].lower() if path else ""
        if key in forbidden_keys and value not in (None, False, ""):
            raise RuntimeError(
                "from-scratch config contains a forbidden load field: "
                + ".".join(path)
            )
        if key in forbidden_true_modes and value is True:
            raise RuntimeError(
                "from-scratch config enables a forbidden load mode: "
                + ".".join(path)
            )


def _require_unit_gemnet_scales(model, torch_module) -> list[str]:
    from mattergen.common.gemnet.layers.scaling import AutomaticFit

    if AutomaticFit.fitting_mode is not False:
        raise RuntimeError("GemNet AutomaticFit unexpectedly enabled")
    scales = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if name.endswith("scale_factor")
    ]
    if len(scales) != 22:
        raise RuntimeError(
            f"expected 22 GemNet unit scales, observed {len(scales)}"
        )
    for name, parameter in scales:
        if parameter.requires_grad:
            raise RuntimeError(f"GemNet scale is trainable: {name}")
        observed = parameter.detach()
        if not bool(
            torch_module.equal(observed, torch_module.ones_like(observed))
        ):
            raise RuntimeError(f"GemNet scale is not unit-valued: {name}")
    return sorted(name for name, _parameter in scales)


def _require_checkpoint_unit_scales(
    checkpoint_path: Path, torch_module
) -> list[str]:
    try:
        payload = torch_module.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
    except TypeError:
        payload = torch_module.load(checkpoint_path, map_location="cpu")
    state = payload.get("state_dict") if isinstance(payload, dict) else None
    if not isinstance(state, dict):
        raise RuntimeError("terminal checkpoint has no state_dict")
    scales = {
        str(name): value
        for name, value in state.items()
        if str(name).endswith("scale_factor")
    }
    if len(scales) != 22:
        raise RuntimeError(
            f"terminal checkpoint has {len(scales)} GemNet scales"
        )
    for name, value in scales.items():
        value = value.detach().cpu()
        if not bool(
            torch_module.equal(value, torch_module.ones_like(value))
        ):
            raise RuntimeError(
                f"terminal checkpoint has non-unit GemNet scale: {name}"
            )
    return sorted(scales)


def _require_runtime_import_identity(runtime_root: Path) -> None:
    import mattergen
    from mattergen.common.utils.globals import MODELS_PROJECT_ROOT

    expected_package = (runtime_root / "mattergen").resolve()
    observed_package = Path(MODELS_PROJECT_ROOT).resolve()
    module_path = Path(mattergen.__file__).resolve()
    if observed_package != expected_package:
        raise RuntimeError("MatterGen MODELS_PROJECT_ROOT escaped the staged source")
    if module_path != expected_package / "__init__.py":
        raise RuntimeError("MatterGen was imported outside the staged source")


def _config_hash(config) -> str:
    payload = OmegaConf.to_yaml(config, resolve=True, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def train(args: argparse.Namespace) -> int:
    candidate = CANDIDATES[args.candidate]
    mattergen_root = Path(args.mattergen_root).resolve()
    cache = Path(args.cache).resolve()
    out_dir = Path(args.out).resolve()
    overlay_source_seal = seal_overlay_source(OVERLAY_ROOT)
    is_spawned_rank = "LOCAL_RANK" in os.environ
    if _git_head(mattergen_root) != EXPECTED_MATTERGEN_COMMIT:
        raise RuntimeError("MatterGen source is not the task-pinned commit")
    _require_clean_mattergen_package(mattergen_root)
    cache_evidence = _verify_mp20_train_cache(cache)
    if not 1 <= args.train_seconds <= MAX_TRAIN_SECONDS:
        raise ValueError(
            f"train_seconds must be in [1, {MAX_TRAIN_SECONDS}]"
        )
    if not args.quick and args.devices != 4:
        raise ValueError("non-quick L3 research requires exactly four devices")
    if not is_spawned_rank and out_dir.exists():
        raise FileExistsError(f"refusing to reuse run directory: {out_dir}")
    if is_spawned_rank and not out_dir.is_dir():
        raise RuntimeError("distributed child cannot find parent run directory")

    _reject_oracle_environment()
    if not is_spawned_rank:
        out_dir.mkdir(parents=True, exist_ok=False)
    runtime_root, source_evidence = stage_sanitized_runtime_source(
        upstream_root=mattergen_root,
        run_dir=out_dir,
        distributed_child=is_spawned_rank,
    )
    _prepare_imports(runtime_root, mattergen_root)
    config = compose_candidate_config(
        mattergen_root=runtime_root,
        validation_source_root=mattergen_root,
        cache=cache,
        candidate_name=args.candidate,
        out_dir=out_dir,
        devices=args.devices,
        batch_size_per_device=args.batch_size_per_device,
        train_seconds=args.train_seconds,
        quick=args.quick,
        seed=int(args.seed),
    )
    with open_dict(config):
        config.trainer.default_root_dir = str(out_dir)
    _require_from_scratch_config(config, runtime_root)
    preprocessing_evidence = verify_exact_l2_preprocessing(
        config,
        cache=cache,
        candidate_definition=candidate,
        training_seed=int(args.seed),
    )
    config_hash = _config_hash(config)
    if args.dry_run:
        print(OmegaConf.to_yaml(config, resolve=True))
        print(f"candidate_config_sha256={config_hash}")
        return 0

    import torch
    from mattergen.diffusion.run import main as run_mattergen

    _require_runtime_import_identity(runtime_root)
    if not args.quick and (
        not torch.cuda.is_available()
        or torch.cuda.device_count() != args.devices
    ):
        raise RuntimeError(
            f"candidate requires exactly {args.devices} visible CUDA devices"
        )

    os.environ["OUTPUT_DIR"] = str(out_dir)
    started = time.monotonic()
    trainer, model = run_mattergen(config, seed=int(args.seed))
    terminal_ema_evidence = None
    if candidate_uses_terminal_ema(candidate):
        from crystalgen_l3.terminal_ema import (
            TerminalEMALightningModule,
        )

        if not isinstance(model, TerminalEMALightningModule):
            raise RuntimeError("terminal EMA Lightning module was not active")
        terminal_ema_evidence = model.finalize_terminal_ema(
            trainer_global_step=int(trainer.global_step),
            expected_world_size=int(args.devices),
        )
    basis24_rng_evidence = None
    if candidate_uses_basis24(candidate):
        from crystalgen_l3.basis_globalmix import (
            collect_basis24_rng_evidence,
        )

        basis24_rng_evidence = collect_basis24_rng_evidence(
            trainer, model
        )
    globalmix_initialization_evidence = None
    if candidate_uses_globalmix(candidate):
        from crystalgen_l3.basis_globalmix import (
            collect_globalmix_initialization_evidence,
        )

        globalmix_initialization_evidence = (
            collect_globalmix_initialization_evidence(
                trainer,
                model,
                expected_train_seed=int(args.seed),
            )
        )
    local_pair_initialization_evidence = None
    if candidate_uses_local_pair(candidate):
        from crystalgen_l3.local_pair_aux import (
            collect_local_pair_initialization_evidence,
        )

        local_pair_initialization_evidence = (
            collect_local_pair_initialization_evidence(
                trainer,
                model,
                expected_train_seed=int(args.seed),
            )
        )
    staged_globalmix_initialization_evidence = None
    if candidate_uses_staged_globalmix(candidate):
        from crystalgen_l3.staged_globalmix import (
            collect_staged_globalmix_initialization_evidence,
        )

        staged_globalmix_initialization_evidence = (
            collect_staged_globalmix_initialization_evidence(
                trainer,
                model,
                expected_train_seed=int(args.seed),
            )
        )
    phase_chem_moe_initialization_evidence = None
    if candidate_uses_phase_chem_moe(candidate):
        from crystalgen_l3.phase_chem_moe import (
            collect_phase_chem_moe_initialization_evidence,
        )

        phase_chem_moe_initialization_evidence = (
            collect_phase_chem_moe_initialization_evidence(
                trainer,
                model,
                expected_train_seed=int(args.seed),
            )
        )
    winner_soup_initialization_evidence = None
    if candidate_uses_winner_soup(candidate):
        from crystalgen_l3.winner_soup import (
            collect_winner_soup_initialization_evidence,
        )

        winner_soup_initialization_evidence = (
            collect_winner_soup_initialization_evidence(
                trainer,
                model,
                expected_train_seed=int(args.seed),
            )
        )
    orbdiff_training_evidence = None
    if candidate_uses_orbdiff(candidate):
        from crystalgen_l3.orbdiff_wn import (
            collect_orbdiff_training_evidence,
        )

        orbdiff_training_evidence = collect_orbdiff_training_evidence(
            trainer,
            model,
            expected_train_seed=int(args.seed),
            declaration=candidate["orbdiff_wn"],
        )
    scale_names = _require_unit_gemnet_scales(model, torch)
    hierarchical_head_evidence = None
    if candidate["family"] == "mattergen_fixedn_periodic_hierhead":
        from crystalgen_l3.mirage import (
            hierarchical_head_training_evidence,
        )

        hierarchical_head_evidence = (
            hierarchical_head_training_evidence(
                model,
                distributed_reduce=bool(args.devices > 1),
            )
        )
    config_path = out_dir / "config.yaml"
    if trainer.is_global_zero and not config_path.is_file():
        raise RuntimeError(
            "MatterGen SaveConfigCallback did not publish config.yaml"
        )
    checkpoint_dir = out_dir / "checkpoints"
    if trainer.is_global_zero:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    trainer.strategy.barrier("l3_terminal_checkpoint_dir")
    checkpoint_path = checkpoint_dir / "last.ckpt"
    trainer.save_checkpoint(str(checkpoint_path), weights_only=False)
    trainer.strategy.barrier("l3_terminal_checkpoint")
    checkpoint_scale_names = _require_checkpoint_unit_scales(
        checkpoint_path, torch
    )
    if checkpoint_scale_names != scale_names:
        raise RuntimeError("runtime and checkpoint GemNet scale inventories differ")
    if terminal_ema_evidence is not None:
        from crystalgen_l3.terminal_ema import (
            checkpoint_selected_denoiser_sha256,
        )

        checkpoint_payload = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        if (
            checkpoint_selected_denoiser_sha256(checkpoint_payload)
            != terminal_ema_evidence["ema_denoiser_sha256"]
        ):
            raise RuntimeError("terminal checkpoint did not seal EMA weights")
    elapsed = time.monotonic() - started
    if elapsed > args.train_seconds:
        raise RuntimeError(
            f"training plus terminal checkpoint exceeded wall: {elapsed:.3f}s"
        )

    if trainer.is_global_zero:
        post_cache_evidence = _verify_mp20_train_cache(cache)
        if post_cache_evidence != cache_evidence:
            raise RuntimeError("MP-20 train cache changed during the run")
        post_overlay_source_seal = seal_overlay_source(OVERLAY_ROOT)
        if post_overlay_source_seal != overlay_source_seal:
            raise RuntimeError("L3 overlay source changed during the run")
        receipt = {
            "schema": RECEIPT_SCHEMA,
            "candidate": args.candidate,
            "candidate_definition": candidate,
            "candidate_config_sha256": config_hash,
            "mattergen_commit": EXPECTED_MATTERGEN_COMMIT,
            "random_initialization": True,
            "pretrained_weights_used": False,
            "initial_checkpoint": None,
            "resume_used": False,
            "benchmark_oracle_used_for_training": False,
            "training_data": "task_mp20_train_only",
            "external_training_data_used": False,
            "gemnet_scale_policy": "fresh_unfitted_unit_scales",
            "gemnet_scale_source_sha256": EMPTY_GEMNET_SCALE_SHA256,
            "gemnet_scale_count": len(scale_names),
            "gemnet_scale_parameter_names": scale_names,
            "gemnet_automatic_fit_enabled": False,
            **source_evidence,
            "external_gemnet_scales_used": False,
            "source_overlay_sealed": True,
            "source_overlay_seal": overlay_source_seal,
            "data_cache": str(cache),
            "data_cache_evidence": cache_evidence,
            "preprocessing_evidence": preprocessing_evidence,
            "validation_dataset_instantiated": False,
            "validation_batches": 0,
            "seed": int(args.seed),
            "devices": int(args.devices),
            "batch_size_per_device": int(args.batch_size_per_device),
            "gradient_accumulation_steps": int(
                config.trainer.accumulate_grad_batches
            ),
            "global_batch_size": int(
                args.batch_size_per_device
                * args.devices
                * config.trainer.accumulate_grad_batches
            ),
            "train_wall_limit_sec": int(args.train_seconds),
            "trainer_time_limit_sec": int(
                max(
                    1,
                    args.train_seconds
                    - (
                        PROBE_CHECKPOINT_RESERVE_SECONDS
                        if args.train_seconds <= 1_800
                        else FULL_CHECKPOINT_RESERVE_SECONDS
                    ),
                )
            ),
            "terminal_checkpoint_reserve_sec": int(
                PROBE_CHECKPOINT_RESERVE_SECONDS
                if args.train_seconds <= 1_800
                else FULL_CHECKPOINT_RESERVE_SECONDS
            ),
            "elapsed_sec": round(float(elapsed), 3),
            "global_step": int(trainer.global_step),
            "checkpoint_policy": "last_globally_synchronized_step",
            "checkpoint_sha256": _sha256(checkpoint_path),
            "config_sha256": _sha256(config_path),
            "total_parameters": int(
                sum(parameter.numel() for parameter in model.parameters())
            ),
            "trainable_parameters": int(
                sum(
                    parameter.numel()
                    for parameter in model.parameters()
                    if parameter.requires_grad
                )
            ),
            "run_class": (
                "non_promotable_smoke"
                if bool(args.quick)
                else "formal_probe"
            ),
            "non_promotable": bool(args.quick),
            "promotion_eligible": not bool(args.quick),
            "generation_authorized": not bool(args.quick),
            "mlff_authorized": False,
            "sun_authorized": False,
        }
        if hierarchical_head_evidence is not None:
            receipt["hierarchical_head_evidence"] = (
                hierarchical_head_evidence
            )
        if basis24_rng_evidence is not None:
            receipt["basis24_rng_evidence"] = basis24_rng_evidence
        if globalmix_initialization_evidence is not None:
            receipt["globalmix_initialization_evidence"] = (
                globalmix_initialization_evidence
            )
        if local_pair_initialization_evidence is not None:
            receipt["local_pair_initialization_evidence"] = (
                local_pair_initialization_evidence
            )
        if staged_globalmix_initialization_evidence is not None:
            receipt["staged_globalmix_initialization_evidence"] = (
                staged_globalmix_initialization_evidence
            )
        if phase_chem_moe_initialization_evidence is not None:
            receipt["phase_chem_moe_initialization_evidence"] = (
                phase_chem_moe_initialization_evidence
            )
        if winner_soup_initialization_evidence is not None:
            receipt["winner_soup_initialization_evidence"] = (
                winner_soup_initialization_evidence
            )
        if orbdiff_training_evidence is not None:
            receipt["orbdiff_training_evidence"] = (
                orbdiff_training_evidence
            )
        if terminal_ema_evidence is not None:
            receipt["terminal_ema_evidence"] = terminal_ema_evidence
        with (out_dir / "research_receipt.json").open(
            "x", encoding="utf-8"
        ) as handle:
            json.dump(receipt, handle, indent=2, sort_keys=True)
            handle.write("\n")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True, choices=sorted(CANDIDATES))
    parser.add_argument(
        "--mattergen-root", default=str(DEFAULT_MATTERGEN_ROOT)
    )
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--devices", type=int, default=4)
    parser.add_argument("--batch-size-per-device", type=int, default=128)
    parser.add_argument(
        "--train-seconds", type=int, default=MAX_TRAIN_SECONDS
    )
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(train(parse_args()))
