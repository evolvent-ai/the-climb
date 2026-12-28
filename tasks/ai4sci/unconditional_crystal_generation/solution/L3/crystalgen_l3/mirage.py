"""Variable-cardinality MatterGen components.

The representation follows the scientific idea of mirage infusion while
preserving MatterGen's joint A/X/L GemNetT topology.  NULL is a persistent data
state and is intentionally distinct from the absorbing D3PM corruption mask.
"""

from __future__ import annotations

import hashlib
import json
import math
from functools import partial
from typing import Dict, Literal, Optional

import torch
from torch import nn

from mattergen.common.data.chemgraph import ChemGraph
from mattergen.common.diffusion.corruption import (
    LatticeVPSDE,
    NumAtomsVarianceAdjustedWrappedVESDE,
)
from mattergen.common.gemnet.layers.embedding_block import AtomEmbedding
from mattergen.common.utils.globals import MAX_ATOMIC_NUM, SELECTED_ATOMIC_NUMBERS
from mattergen.denoiser import GemNetTDenoiser
from mattergen.diffusion.corruption.corruption import Corruption
from mattergen.diffusion.corruption.sde_lib import (
    VESDE as BaseVESDE,
    maybe_expand,
)
from mattergen.diffusion.d3pm.d3pm import compute_kl_reverse_process
from mattergen.diffusion.discrete_time import to_discrete_time
from mattergen.diffusion.losses import SummedFieldLoss
from mattergen.diffusion.model_target import ModelTarget
from mattergen.diffusion.training.field_loss import (
    aggregate_per_sample,
    denoising_score_matching,
)
from mattergen.diffusion.wrapped.wrapped_normal_loss import wrapped_normal_score


NULL_ATOM = 0
MASK_ATOM = MAX_ATOMIC_NUM + 1
NUM_MIRAGE_STATES = MAX_ATOMIC_NUM + 2
NUM_MATTERGEN_ATOM_STATES = MAX_ATOMIC_NUM + 1

HIERARCHICAL_ELEMENT_HEAD_SCHEMA = (
    "mattergen_fixedn_residual_group_period_v1"
)
HIERARCHICAL_ELEMENT_MAPPING_SCHEMA = (
    "iupac_group_period_real_z_1_100_v1"
)
HIERARCHICAL_ELEMENT_MAPPING_SHA256 = (
    "5c9d7643a7afeb12394a41f451f34ebcd529b75ad9d1b796d0bf30a1d25bbb5c"
)
HIERARCHICAL_GROUP_RULE = (
    "channel_0=f_block_without_standard_group;"
    "channels_1_to_18=IUPAC_group;"
    "La_Z57_and_Ac_Z89=group_3"
)
HIERARCHICAL_PERIOD_RULE = (
    "channels_0_to_6=periods_1_to_7"
)
HIERARCHICAL_COMBINATION_RULE = (
    "real_Z=residual_Z+(group_gZ+period_pZ)/sqrt(2);"
    "MASK_class_100=residual_only"
)
HIERARCHICAL_GROUP_CHANNELS = 19
HIERARCHICAL_PERIOD_CHANNELS = 7
HIERARCHICAL_STRUCTURED_SCALE = math.sqrt(0.5)
HIERARCHICAL_TRAINING_EVIDENCE_SCHEMA = (
    "hundred_climbs.crystalgen_sun."
    "hierarchical_element_head_training.v1"
)
HIERARCHICAL_GENERATION_EVIDENCE_SCHEMA = (
    "hundred_climbs.crystalgen_sun."
    "hierarchical_element_head_generation.v1"
)

# Output class j corresponds to real atomic number Z=j+1. Group channel zero
# is deliberately reserved for f-block elements without an unambiguous
# standard IUPAC group. La and Ac remain the explicit group-3 anchors; the
# remainder of the lanthanides (Ce-Lu) and the available actinides (Th-Fm)
# use channel zero. These constants are model architecture, not learned or
# externally supplied per-structure attributes.
HIERARCHICAL_GROUP_INDEX_BY_REAL_CLASS = (
    1,
    18,
    1,
    2,
    13,
    14,
    15,
    16,
    17,
    18,
    1,
    2,
    13,
    14,
    15,
    16,
    17,
    18,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    1,
    2,
    3,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    1,
    2,
    3,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
)
HIERARCHICAL_PERIOD_INDEX_BY_REAL_CLASS = (
    (0,) * 2
    + (1,) * 8
    + (2,) * 8
    + (3,) * 18
    + (4,) * 18
    + (5,) * 32
    + (6,) * 14
)


def hierarchical_element_mapping_payload() -> dict[str, list[int]]:
    """Return the canonical fixed class mappings used by the output head."""

    payload = {
        "group_index_by_real_class": list(
            HIERARCHICAL_GROUP_INDEX_BY_REAL_CLASS
        ),
        "period_index_by_real_class": list(
            HIERARCHICAL_PERIOD_INDEX_BY_REAL_CLASS
        ),
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    if hashlib.sha256(encoded).hexdigest() != HIERARCHICAL_ELEMENT_MAPPING_SHA256:
        raise RuntimeError("hierarchical element mapping digest mismatch")
    return payload


def hierarchical_element_static_identity() -> dict[str, object]:
    """Describe the exact non-learned architecture and class indexing."""

    mapping = hierarchical_element_mapping_payload()
    return {
        "head_schema": HIERARCHICAL_ELEMENT_HEAD_SCHEMA,
        "mapping_schema": HIERARCHICAL_ELEMENT_MAPPING_SCHEMA,
        "mapping_sha256": HIERARCHICAL_ELEMENT_MAPPING_SHA256,
        **mapping,
        "real_element_class_count": MAX_ATOMIC_NUM,
        "mask_class_index": MAX_ATOMIC_NUM,
        "group_channels": HIERARCHICAL_GROUP_CHANNELS,
        "period_channels": HIERARCHICAL_PERIOD_CHANNELS,
        "group_rule": HIERARCHICAL_GROUP_RULE,
        "period_rule": HIERARCHICAL_PERIOD_RULE,
        "combination_rule": HIERARCHICAL_COMBINATION_RULE,
        "structured_scale": HIERARCHICAL_STRUCTURED_SCALE,
        "structured_terminal_initialization": "strict_zero_weight_and_bias",
        "mapping_source": "fixed_architecture_constants_not_sample_metadata",
    }


def local_mirage_slot_count(
    hint: int,
    *,
    max_slots: int = 20,
    slack: int = 4,
) -> int:
    """Return the deterministic local-slack tensor size for one hint."""

    hint = int(hint)
    max_slots = int(max_slots)
    slack = int(slack)
    if max_slots != 20:
        raise ValueError("local Mirage must preserve the MP-20 maximum")
    if slack != 4:
        raise ValueError("local Mirage v1 requires exactly four slack slots")
    if not 1 <= hint <= max_slots:
        raise ValueError("local Mirage hint is outside MP-20")
    return min(max_slots, hint + slack)


def local_mirage_training_layout(
    clean_count: int,
    hint_delta: int,
    *,
    max_slots: int = 20,
    slack: int = 4,
    hint_delta_min: int = -4,
    hint_delta_max: int = 4,
) -> tuple[int, int]:
    """Map clean count and bounded hint noise to ``(hint, slot_count)``.

    This function is deliberately pure so the exact layout can be audited
    exhaustively without invoking a data-loader RNG.
    """

    clean_count = int(clean_count)
    hint_delta = int(hint_delta)
    hint_delta_min = int(hint_delta_min)
    hint_delta_max = int(hint_delta_max)
    if max_slots != 20 or slack != 4:
        raise ValueError("local Mirage v1 layout parameters changed")
    if (hint_delta_min, hint_delta_max) != (-4, 4):
        raise ValueError("local Mirage v1 hint support changed")
    if not 1 <= clean_count <= max_slots:
        raise ValueError("clean atom count is outside MP-20")
    if not hint_delta_min <= hint_delta <= hint_delta_max:
        raise ValueError("hint delta is outside the registered support")
    hint = min(max_slots, max(1, clean_count + hint_delta))
    slot_count = local_mirage_slot_count(
        hint, max_slots=max_slots, slack=slack
    )
    if not clean_count <= slot_count <= max_slots:
        raise RuntimeError("local Mirage layout cannot retain all clean atoms")
    return hint, slot_count


class PadMirageAtoms:
    """Pad a clean structure to a fixed number of persistent atom slots."""

    def __init__(self, slot_count: int = 20):
        if not 1 <= int(slot_count) <= 20:
            raise ValueError("slot_count must respect the task's [1, 20] boundary")
        self.slot_count = int(slot_count)

    def __call__(self, sample: ChemGraph) -> ChemGraph:
        clean_count = int(sample.num_atoms)
        if not 1 <= clean_count <= self.slot_count:
            raise ValueError(
                f"clean atom count {clean_count} exceeds {self.slot_count} slots"
            )
        missing = self.slot_count - clean_count
        if missing:
            # A NULL slot still needs a periodic coordinate so that it can
            # acquire local geometric context and become a real atom.
            null_pos = torch.rand(
                (missing, 3), dtype=sample.pos.dtype, device=sample.pos.device
            )
            null_types = torch.full(
                (missing,),
                NULL_ATOM,
                dtype=sample.atomic_numbers.dtype,
                device=sample.atomic_numbers.device,
            )
            pos = torch.cat((sample.pos, null_pos), dim=0)
            atomic_numbers = torch.cat(
                (sample.atomic_numbers, null_types), dim=0
            )
        else:
            pos = sample.pos
            atomic_numbers = sample.atomic_numbers

        return sample.replace(
            pos=pos,
            atomic_numbers=atomic_numbers,
            # GemNet and the position corruption use the tensor slot count.
            num_atoms=torch.as_tensor(
                self.slot_count,
                dtype=sample.num_atoms.dtype,
                device=sample.num_atoms.device,
            ),
            num_nodes=self.slot_count,
            # The lattice prior must retain the clean physical atom count.
            lattice_num_atoms=torch.as_tensor(
                clean_count,
                dtype=sample.num_atoms.dtype,
                device=sample.num_atoms.device,
            ),
        )


class PadLocalMirageAtoms:
    """Pad to a bounded neighborhood around a perturbed atom-count hint.

    The model sees ``num_atoms=S`` only through node batching and sees
    ``lattice_num_atoms=h`` only through the lattice/position priors.  The
    clean count ``N`` is represented solely by which target slots are real.
    """

    def __init__(
        self,
        max_slots: int = 20,
        slack: int = 4,
        hint_delta_min: int = -4,
        hint_delta_max: int = 4,
    ):
        self.max_slots = int(max_slots)
        self.slack = int(slack)
        self.hint_delta_min = int(hint_delta_min)
        self.hint_delta_max = int(hint_delta_max)
        # Exercise the complete parameter seal once at construction.
        local_mirage_training_layout(
            1,
            self.hint_delta_min,
            max_slots=self.max_slots,
            slack=self.slack,
            hint_delta_min=self.hint_delta_min,
            hint_delta_max=self.hint_delta_max,
        )

    def __call__(self, sample: ChemGraph) -> ChemGraph:
        clean_count = int(sample.num_atoms)
        hint_delta = int(
            torch.randint(
                self.hint_delta_min,
                self.hint_delta_max + 1,
                (),
            ).item()
        )
        hint, slot_count = local_mirage_training_layout(
            clean_count,
            hint_delta,
            max_slots=self.max_slots,
            slack=self.slack,
            hint_delta_min=self.hint_delta_min,
            hint_delta_max=self.hint_delta_max,
        )
        missing = slot_count - clean_count
        if missing:
            null_pos = torch.rand(
                (missing, 3),
                dtype=sample.pos.dtype,
                device=sample.pos.device,
            )
            null_types = torch.full(
                (missing,),
                NULL_ATOM,
                dtype=sample.atomic_numbers.dtype,
                device=sample.atomic_numbers.device,
            )
            pos = torch.cat((sample.pos, null_pos), dim=0)
            atomic_numbers = torch.cat(
                (sample.atomic_numbers, null_types), dim=0
            )
        else:
            pos = sample.pos
            atomic_numbers = sample.atomic_numbers
        return sample.replace(
            pos=pos,
            atomic_numbers=atomic_numbers,
            num_atoms=torch.as_tensor(
                slot_count,
                dtype=sample.num_atoms.dtype,
                device=sample.num_atoms.device,
            ),
            num_nodes=slot_count,
            lattice_num_atoms=torch.as_tensor(
                hint,
                dtype=sample.num_atoms.dtype,
                device=sample.num_atoms.device,
            ),
        )


class PrepareMirageSamplingSlots:
    """Turn a train-prior atom-count draw into a 20-slot sampling template."""

    def __init__(self, slot_count: int = 20):
        self.slot_count = int(slot_count)
        if not 1 <= self.slot_count <= 20:
            raise ValueError("invalid sampling slot count")

    def __call__(self, sample: ChemGraph) -> ChemGraph:
        lattice_hint = int(sample.num_atoms)
        if not 1 <= lattice_hint <= 20:
            raise ValueError("lattice atom-count hint is outside MP-20")
        # The values are placeholders; every corrupted field is replaced by
        # its prior before the first reverse step.
        return sample.replace(
            pos=torch.full(
                (self.slot_count, 3),
                torch.nan,
                dtype=sample.pos.dtype,
                device=sample.pos.device,
            ),
            atomic_numbers=torch.full(
                (self.slot_count,),
                -1,
                dtype=sample.atomic_numbers.dtype,
                device=sample.atomic_numbers.device,
            ),
            num_atoms=torch.as_tensor(
                self.slot_count,
                dtype=sample.num_atoms.dtype,
                device=sample.num_atoms.device,
            ),
            num_nodes=self.slot_count,
            lattice_num_atoms=torch.as_tensor(
                lattice_hint,
                dtype=sample.num_atoms.dtype,
                device=sample.num_atoms.device,
            ),
        )


class PrepareLocalMirageSamplingSlots:
    """Expand one sealed MP-20 count hint by four local NULL slots."""

    def __init__(self, max_slots: int = 20, slack: int = 4):
        self.max_slots = int(max_slots)
        self.slack = int(slack)
        local_mirage_slot_count(
            1, max_slots=self.max_slots, slack=self.slack
        )

    def __call__(self, sample: ChemGraph) -> ChemGraph:
        hint = int(sample.num_atoms)
        slot_count = local_mirage_slot_count(
            hint, max_slots=self.max_slots, slack=self.slack
        )
        return sample.replace(
            pos=torch.full(
                (slot_count, 3),
                torch.nan,
                dtype=sample.pos.dtype,
                device=sample.pos.device,
            ),
            atomic_numbers=torch.full(
                (slot_count,),
                -1,
                dtype=sample.atomic_numbers.dtype,
                device=sample.atomic_numbers.device,
            ),
            num_atoms=torch.as_tensor(
                slot_count,
                dtype=sample.num_atoms.dtype,
                device=sample.num_atoms.device,
            ),
            num_nodes=slot_count,
            lattice_num_atoms=torch.as_tensor(
                hint,
                dtype=sample.num_atoms.dtype,
                device=sample.num_atoms.device,
            ),
        )


class ConfigurableLatticeVPSDE(LatticeVPSDE):
    """MatterGen lattice SDE with an explicit physical-count field."""

    @staticmethod
    def from_vpsde_config(
        vpsde_config, limit_info_key: str = "lattice_num_atoms"
    ):
        return ConfigurableLatticeVPSDE(
            **vpsde_config, limit_info_key=limit_info_key
        )

    def __init__(
        self,
        *args,
        limit_info_key: str = "lattice_num_atoms",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._limit_info_key = str(limit_info_key)


class ConfigurableNumAtomsVarianceAdjustedWrappedVESDE(
    NumAtomsVarianceAdjustedWrappedVESDE
):
    """MatterGen position SDE with separate scale and indexing counts.

    MatterGen uses ``N**(-1/3)`` to scale the fractional-coordinate noise.
    Mirage pads every graph to a fixed number of tensor slots, so the count
    that indexes those tensors is no longer the physical count that should set
    the variance.  Keeping the two fields explicit preserves both contracts.
    """

    def __init__(
        self,
        wrapping_boundary: float | torch.Tensor = 1.0,
        sigma_min: float = 0.01,
        sigma_max: float = 5.0,
        variance_info_key: str = "lattice_num_atoms",
        batch_index_info_key: str = "num_atoms",
    ):
        super().__init__(
            wrapping_boundary=wrapping_boundary,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            limit_info_key=str(variance_info_key),
        )
        self.variance_info_key = str(variance_info_key)
        self.batch_index_info_key = str(batch_index_info_key)

    def std_scaling(self, batch) -> torch.Tensor:
        physical_count = batch[self.variance_info_key]
        # Positivity is enforced once by PadMirageAtoms / the sampling template
        # and by the sealed MP-20 count check.  Do not turn a per-step CUDA
        # tensor reduction into a Python bool here: marginal_prob and sde call
        # this hot path repeatedly.
        if physical_count.ndim != 1:
            raise ValueError("position variance counts must be 1D")
        return physical_count ** (-1 / 3)

    def prior_sampling(
        self,
        shape: torch.Size | tuple,
        conditioning_data=None,
        batch_idx=None,
    ) -> torch.Tensor:
        if conditioning_data is None:
            raise ValueError("position prior requires conditioning data")
        if not shape:
            raise ValueError("position prior requires a node dimension")

        physical_count = conditioning_data[self.variance_info_key]
        tensor_count = conditioning_data[self.batch_index_info_key]
        if (
            physical_count.ndim != 1
            or tensor_count.ndim != 1
            or physical_count.shape != tensor_count.shape
            or bool((physical_count <= 0).any())
            or bool((tensor_count <= 0).any())
        ):
            raise ValueError("position prior count fields are inconsistent")

        expected_batch_idx = torch.repeat_interleave(
            torch.arange(
                tensor_count.shape[0],
                device=tensor_count.device,
                dtype=torch.long,
            ),
            tensor_count.long(),
            dim=0,
        )
        if expected_batch_idx.numel() != int(shape[0]):
            raise ValueError(
                "position prior shape does not match its tensor-slot counts"
            )
        if batch_idx is None:
            batch_idx = expected_batch_idx
        else:
            batch_idx = batch_idx.to(
                device=expected_batch_idx.device, dtype=torch.long
            )
            if not torch.equal(batch_idx, expected_batch_idx):
                raise ValueError(
                    "position prior batch index disagrees with tensor slots"
                )

        # Bypass the wrapped parent so scaling happens before the only wrap.
        prior = BaseVESDE.prior_sampling(self, shape=shape).to(
            physical_count.device
        )
        std_scale = self.std_scaling(conditioning_data).to(
            device=prior.device, dtype=prior.dtype
        )
        return self.wrap(
            prior * maybe_expand(std_scale, batch_idx, like=prior)
        )


def _periodic_table_features() -> torch.Tensor:
    """Return fixed period/group coordinates for real elements and specials."""

    table = torch.zeros((NUM_MIRAGE_STATES, 2), dtype=torch.float)
    # Pymatgen is already a task dependency.  These are immutable chemical
    # descriptors, not fitted data or property labels.
    from pymatgen.core.periodic_table import Element

    for atomic_number in range(1, MAX_ATOMIC_NUM + 1):
        element = Element.from_Z(atomic_number)
        period = float(element.row or 0)
        group = float(element.group or 3)
        table[atomic_number, 0] = (period / 7.0) * 2.0 - 1.0
        table[atomic_number, 1] = (group / 18.0) * 2.0 - 1.0
    return table


def _mattergen_zero_based_periodic_table_features() -> torch.Tensor:
    """Map real elements and MASK onto MatterGen's 101 D3PM class rows.

    MatterGen presents one-based runtime tokens to GemNet, but its atom D3PM
    has zero-based classes: real atomic numbers 1..100 map to rows 0..99 and
    runtime MASK=101 maps to row 100.  Mirage uses a different direct-index
    state space, so this shift must remain explicit.
    """

    direct_index = _periodic_table_features()
    return torch.cat(
        (
            direct_index[1 : MAX_ATOMIC_NUM + 1],
            direct_index[MASK_ATOM : MASK_ATOM + 1],
        ),
        dim=0,
    )


class MatterGenPeriodicAtomEmbedding(AtomEmbedding):
    """MatterGen's fixed-N atom embedding plus fixed period/group features."""

    def __init__(
        self,
        emb_size: int,
        with_mask_type: bool = True,
        periodic_features: bool = True,
    ):
        if with_mask_type is not True:
            raise ValueError(
                "fixed-N periodic2 requires MatterGen mask diffusion"
            )
        # Preserve the upstream learned embedding shape and initialization.
        super().__init__(
            emb_size=int(emb_size), with_mask_type=with_mask_type
        )
        self.use_periodic_features = bool(periodic_features)
        if self.use_periodic_features:
            features = _mattergen_zero_based_periodic_table_features()
            if features.shape != (MAX_ATOMIC_NUM + 1, 2):
                raise RuntimeError("fixed-N periodic feature table is invalid")
            self.register_buffer("periodic_table_features", features)
            self.periodic_projection = nn.Linear(
                2, self.emb_size, bias=False
            )
        else:
            self.register_buffer(
                "periodic_table_features",
                torch.empty((0, 2)),
                persistent=False,
            )
            self.periodic_projection = None

    def forward(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
        # D3PM offset=1 means runtime Z/MASK tokens index zero-based model
        # rows through Z-1.  In particular, MASK=101 owns row 100 and carries
        # no period/group signal.
        class_index = atomic_numbers.long() - 1
        output = self.embeddings(class_index)
        if self.periodic_projection is not None:
            output = output + self.periodic_projection(
                self.periodic_table_features[class_index]
            )
        return output


class ZeroInitializedLinear(nn.Module):
    """A linear layer whose construction consumes no random-number stream."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        if self.in_features <= 0 or self.out_features <= 0:
            raise ValueError("zero-initialized linear dimensions must be positive")
        self.weight = nn.Parameter(
            torch.zeros((self.out_features, self.in_features))
        )
        self.bias = nn.Parameter(torch.zeros(self.out_features))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(inputs, self.weight, self.bias)


class HierarchicalElementLogitHead(nn.Module):
    """Residual MatterGen atom head with fixed group/period parameter sharing.

    The original 101-way linear layer remains the unrestricted residual path.
    The two new branches emit group and period logits from the same GemNet node
    embeddings. Real-element class ``Z-1`` receives the corresponding two
    shared logits, scaled by ``1/sqrt(2)``; corruption MASK class 100 is copied
    directly from the original residual head.

    Both structured branches are strictly zero initialized, so replacing a
    MatterGen ``fc_atom`` with this module changes no output bit at
    initialization. Detached accumulators expose an observation-only training
    diagnostic and never enter the loss graph.
    """

    def __init__(self, residual: nn.Linear):
        super().__init__()
        if (
            not isinstance(residual, nn.Linear)
            or int(residual.out_features) != NUM_MATTERGEN_ATOM_STATES
        ):
            raise ValueError(
                "hierarchical head requires MatterGen's 101-way residual head"
            )
        self.residual = residual
        self.group = ZeroInitializedLinear(
            int(residual.in_features), HIERARCHICAL_GROUP_CHANNELS
        )
        self.period = ZeroInitializedLinear(
            int(residual.in_features), HIERARCHICAL_PERIOD_CHANNELS
        )

        mapping = hierarchical_element_mapping_payload()
        self.register_buffer(
            "group_index_by_real_class",
            torch.tensor(
                mapping["group_index_by_real_class"], dtype=torch.long
            ),
        )
        self.register_buffer(
            "period_index_by_real_class",
            torch.tensor(
                mapping["period_index_by_real_class"], dtype=torch.long
            ),
        )
        # This tensor is created lazily on the first training-forward device
        # and is intentionally *not* a registered buffer. DDP broadcasts every
        # registered buffer from rank zero before forward by default, including
        # non-persistent buffers, which would corrupt per-rank accumulation.
        # Lightning also moves registered buffers to CPU during Trainer
        # teardown; keeping this observation-only tensor unregistered leaves it
        # on the NCCL device for the post-fit all-reduce.
        self._diagnostic_sums: Optional[torch.Tensor] = None

    @property
    def structured_trainable_parameters(self) -> int:
        return int(
            sum(parameter.numel() for parameter in self.group.parameters())
            + sum(parameter.numel() for parameter in self.period.parameters())
        )

    def structured_contribution(
        self, node_embeddings: torch.Tensor
    ) -> torch.Tensor:
        group_logits = self.group(node_embeddings)
        period_logits = self.period(node_embeddings)
        return (
            group_logits[..., self.group_index_by_real_class]
            + period_logits[..., self.period_index_by_real_class]
        ) * HIERARCHICAL_STRUCTURED_SCALE

    def _record_probe_diagnostic(
        self,
        residual_real_logits: torch.Tensor,
        structured_real_logits: torch.Tensor,
    ) -> None:
        if not self.training or not torch.is_grad_enabled():
            return
        with torch.no_grad():
            if self._diagnostic_sums is None:
                self._diagnostic_sums = torch.zeros(
                    (3,),
                    dtype=torch.double,
                    device=residual_real_logits.device,
                )
            if self._diagnostic_sums.device != residual_real_logits.device:
                raise RuntimeError(
                    "hierarchical diagnostic moved away from the training device"
                )
            self._diagnostic_sums[0].add_(
                residual_real_logits.detach().float().square().sum()
            )
            self._diagnostic_sums[1].add_(
                structured_real_logits.detach().float().square().sum()
            )
            self._diagnostic_sums[2].add_(
                residual_real_logits.numel()
            )

    def forward(self, node_embeddings: torch.Tensor) -> torch.Tensor:
        residual_logits = self.residual(node_embeddings)
        residual_real = residual_logits[..., :MAX_ATOMIC_NUM]
        structured_real = self.structured_contribution(node_embeddings)
        self._record_probe_diagnostic(residual_real, structured_real)
        # Keep MASK on the exact original tensor slice: it never receives a
        # group/period contribution.
        return torch.cat(
            (
                residual_real + structured_real,
                residual_logits[..., MAX_ATOMIC_NUM:],
            ),
            dim=-1,
        )

    def local_probe_sums(self) -> torch.Tensor:
        """Return [residual_sq, structured_sq, count] on the head device."""

        if self._diagnostic_sums is None:
            raise RuntimeError("hierarchical logit diagnostic has no observations")
        return self._diagnostic_sums


class MatterGenPeriodicHierarchicalDenoiser(GemNetTDenoiser):
    """Fixed-N periodic2 MatterGen with one structured atom-output head."""

    def __init__(
        self,
        *args,
        hierarchical_head_schema: str,
        hierarchical_mapping_schema: str,
        hierarchical_mapping_sha256: str,
        hierarchical_group_rule: str,
        hierarchical_period_rule: str,
        hierarchical_combination_rule: str,
        hierarchical_structured_scale: float,
        hierarchical_zero_initialization: str,
        **kwargs,
    ):
        observed = {
            "head_schema": str(hierarchical_head_schema),
            "mapping_schema": str(hierarchical_mapping_schema),
            "mapping_sha256": str(hierarchical_mapping_sha256),
            "group_rule": str(hierarchical_group_rule),
            "period_rule": str(hierarchical_period_rule),
            "combination_rule": str(hierarchical_combination_rule),
            "structured_scale": float(hierarchical_structured_scale),
            "structured_terminal_initialization": str(
                hierarchical_zero_initialization
            ),
        }
        expected = hierarchical_element_static_identity()
        for field, value in observed.items():
            if value != expected[field]:
                raise ValueError(
                    f"hierarchical output-head config changed {field}"
                )

        super().__init__(*args, **kwargs)
        self.fc_atom = HierarchicalElementLogitHead(self.fc_atom)


def hierarchical_head_training_evidence(
    model: nn.Module,
    *,
    distributed_reduce: bool,
) -> dict[str, object]:
    """Collect static identity and detached RMS diagnostics from a trained model."""

    try:
        head = model.diffusion_module.model.fc_atom
    except AttributeError as exc:
        raise RuntimeError("trained model has no hierarchical atom head") from exc
    if not isinstance(head, HierarchicalElementLogitHead):
        raise RuntimeError("trained model did not instantiate hierarchical head")

    sums = head.local_probe_sums().detach().clone()
    reduction = "single_process"
    if distributed_reduce:
        import torch.distributed as distributed

        if not distributed.is_available() or not distributed.is_initialized():
            raise RuntimeError(
                "hierarchical DDP diagnostic requested without process group"
            )
        if (
            str(distributed.get_backend()).lower() == "nccl"
            and sums.device.type != "cuda"
        ):
            raise RuntimeError(
                "hierarchical NCCL diagnostic is not on its training CUDA device"
            )
        distributed.all_reduce(sums, op=distributed.ReduceOp.SUM)
        reduction = "sum_across_initialized_ddp_ranks"

    residual_sq, structured_sq, count_float = [
        float(value.item()) for value in sums
    ]
    count = int(round(count_float))
    if count <= 0 or residual_sq < 0.0 or structured_sq < 0.0:
        raise RuntimeError("hierarchical logit diagnostic has no observations")
    residual_rms = math.sqrt(residual_sq / count)
    structured_rms = math.sqrt(structured_sq / count)
    ratio = (
        structured_rms / residual_rms
        if residual_rms > 0.0
        else (0.0 if structured_rms == 0.0 else math.inf)
    )
    if not all(
        math.isfinite(value)
        for value in (residual_rms, structured_rms, ratio)
    ):
        raise RuntimeError("hierarchical logit diagnostic is non-finite")

    identity = hierarchical_element_static_identity()
    return {
        "schema": HIERARCHICAL_TRAINING_EVIDENCE_SCHEMA,
        **identity,
        "structured_trainable_parameters": (
            head.structured_trainable_parameters
        ),
        "probe_logit_rms": {
            "definition": (
                "RMS(structured_real_element_contribution)/"
                "RMS(original_residual_real_element_logits)"
            ),
            "real_logit_observation_count": count,
            "residual_real_element_rms": residual_rms,
            "structured_real_element_rms": structured_rms,
            "structured_to_residual_rms_ratio": ratio,
            "autograd_attachment": "detached_observation_only",
            "loss_modified_by_diagnostic": False,
            "distributed_reduction": reduction,
        },
    }


def _validate_probe_logit_rms(
    value: object, *, expect_distributed: bool
) -> None:
    expected_keys = {
        "definition",
        "real_logit_observation_count",
        "residual_real_element_rms",
        "structured_real_element_rms",
        "structured_to_residual_rms_ratio",
        "autograd_attachment",
        "loss_modified_by_diagnostic",
        "distributed_reduction",
    }
    if not isinstance(value, dict) or set(value) != expected_keys:
        raise ValueError("hierarchical logit diagnostic fields are ambiguous")
    if value["definition"] != (
        "RMS(structured_real_element_contribution)/"
        "RMS(original_residual_real_element_logits)"
    ):
        raise ValueError("hierarchical logit diagnostic definition changed")
    if (
        type(value["real_logit_observation_count"]) is not int
        or value["real_logit_observation_count"] <= 0
        or value["autograd_attachment"] != "detached_observation_only"
        or value["loss_modified_by_diagnostic"] is not False
    ):
        raise ValueError("hierarchical logit diagnostic is not observation-only")
    expected_reduction = (
        "sum_across_initialized_ddp_ranks"
        if expect_distributed
        else "single_process"
    )
    if value["distributed_reduction"] != expected_reduction:
        raise ValueError("hierarchical logit diagnostic reduction changed")
    numeric = [
        value["residual_real_element_rms"],
        value["structured_real_element_rms"],
        value["structured_to_residual_rms_ratio"],
    ]
    if any(
        isinstance(item, bool)
        or not isinstance(item, (int, float))
        or not math.isfinite(float(item))
        or float(item) < 0.0
        for item in numeric
    ):
        raise ValueError("hierarchical logit diagnostic is non-finite")
    residual_rms, structured_rms, ratio = map(float, numeric)
    expected_ratio = (
        structured_rms / residual_rms
        if residual_rms > 0.0
        else 0.0
    )
    if not math.isclose(
        ratio, expected_ratio, rel_tol=1e-12, abs_tol=1e-15
    ):
        raise ValueError("hierarchical logit RMS ratio is inconsistent")


def validate_hierarchical_head_training_evidence(
    value: object,
    *,
    hidden_dim: int,
    expect_distributed: bool,
) -> dict[str, object]:
    """Fail closed on receipt evidence for the structured output head."""

    expected_identity = hierarchical_element_static_identity()
    expected_keys = {
        "schema",
        *expected_identity.keys(),
        "structured_trainable_parameters",
        "probe_logit_rms",
    }
    if not isinstance(value, dict) or set(value) != expected_keys:
        raise ValueError("hierarchical head receipt fields are ambiguous")
    if value["schema"] != HIERARCHICAL_TRAINING_EVIDENCE_SCHEMA:
        raise ValueError("hierarchical head receipt schema changed")
    for key, expected in expected_identity.items():
        if value[key] != expected:
            raise ValueError(f"hierarchical head receipt changed {key}")
    expected_parameters = (
        int(hidden_dim) + 1
    ) * (
        HIERARCHICAL_GROUP_CHANNELS
        + HIERARCHICAL_PERIOD_CHANNELS
    )
    if value["structured_trainable_parameters"] != expected_parameters:
        raise ValueError("hierarchical head parameter count changed")
    _validate_probe_logit_rms(
        value["probe_logit_rms"],
        expect_distributed=expect_distributed,
    )
    return value


def hierarchical_head_runtime_identity(
    model: nn.Module, *, hidden_dim: int
) -> dict[str, object]:
    """Verify the restored module, fixed buffers, and parameter inventory."""

    try:
        head = model.diffusion_module.model.fc_atom
    except AttributeError as exc:
        raise RuntimeError("restored model has no hierarchical atom head") from exc
    if not isinstance(head, HierarchicalElementLogitHead):
        raise RuntimeError("restored model has the wrong atom-output head")
    mapping = hierarchical_element_mapping_payload()
    expected_group = torch.tensor(
        mapping["group_index_by_real_class"],
        dtype=torch.long,
        device=head.group_index_by_real_class.device,
    )
    expected_period = torch.tensor(
        mapping["period_index_by_real_class"],
        dtype=torch.long,
        device=head.period_index_by_real_class.device,
    )
    if (
        int(head.residual.in_features) != int(hidden_dim)
        or int(head.residual.out_features) != NUM_MATTERGEN_ATOM_STATES
        or int(head.group.in_features) != int(hidden_dim)
        or int(head.group.out_features) != HIERARCHICAL_GROUP_CHANNELS
        or int(head.period.in_features) != int(hidden_dim)
        or int(head.period.out_features) != HIERARCHICAL_PERIOD_CHANNELS
        or not torch.equal(head.group_index_by_real_class, expected_group)
        or not torch.equal(head.period_index_by_real_class, expected_period)
    ):
        raise RuntimeError("restored hierarchical head identity changed")
    return {
        **hierarchical_element_static_identity(),
        "structured_trainable_parameters": (
            head.structured_trainable_parameters
        ),
    }


def hierarchical_head_generation_evidence(
    *,
    model: nn.Module,
    training_evidence: object,
    hidden_dim: int,
    expect_distributed_training: bool,
) -> dict[str, object]:
    """Bind strict generation restore to validated training evidence."""

    validated = validate_hierarchical_head_training_evidence(
        training_evidence,
        hidden_dim=hidden_dim,
        expect_distributed=expect_distributed_training,
    )
    return {
        "schema": HIERARCHICAL_GENERATION_EVIDENCE_SCHEMA,
        "training_evidence": validated,
        "runtime_identity": hierarchical_head_runtime_identity(
            model, hidden_dim=hidden_dim
        ),
        "strict_checkpoint_restore_verified": True,
    }


def validate_hierarchical_head_generation_evidence(
    value: object,
    *,
    hidden_dim: int,
    expect_distributed_training: bool,
) -> dict[str, object]:
    """Validate a direct-generation manifest's structured-head evidence."""

    if not isinstance(value, dict) or set(value) != {
        "schema",
        "training_evidence",
        "runtime_identity",
        "strict_checkpoint_restore_verified",
    }:
        raise ValueError(
            "hierarchical generation evidence fields are ambiguous"
        )
    if (
        value["schema"] != HIERARCHICAL_GENERATION_EVIDENCE_SCHEMA
        or value["strict_checkpoint_restore_verified"] is not True
    ):
        raise ValueError("hierarchical generation restore is unverified")
    training = validate_hierarchical_head_training_evidence(
        value["training_evidence"],
        hidden_dim=hidden_dim,
        expect_distributed=expect_distributed_training,
    )
    expected_runtime = {
        key: training[key]
        for key in (
            *hierarchical_element_static_identity().keys(),
            "structured_trainable_parameters",
        )
    }
    if value["runtime_identity"] != expected_runtime:
        raise ValueError(
            "hierarchical runtime identity differs from training evidence"
        )
    return value


class MirageAtomEmbedding(AtomEmbedding):
    """Direct-index embedding for NULL, real elements and corruption MASK."""

    def __init__(
        self,
        emb_size: int,
        with_mask_type: bool = True,
        periodic_features: bool = False,
    ):
        # Do not call AtomEmbedding.__init__: its Z-1 indexing aliases NULL to
        # the final row.
        nn.Module.__init__(self)
        self.emb_size = int(emb_size)
        self.embeddings = nn.Embedding(NUM_MIRAGE_STATES, self.emb_size)
        nn.init.uniform_(self.embeddings.weight, a=-(3.0**0.5), b=3.0**0.5)
        self.use_periodic_features = bool(periodic_features)
        if self.use_periodic_features:
            self.register_buffer(
                "periodic_table_features", _periodic_table_features()
            )
            self.periodic_projection = nn.Linear(
                2, self.emb_size, bias=False
            )
        else:
            self.register_buffer(
                "periodic_table_features",
                torch.empty((0, 2)),
                persistent=False,
            )
            self.periodic_projection = None

    def forward(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
        # The data transform and D3PM/logit masks own token-range validation.
        # Calling min/max and converting them to Python ints here would force
        # two device synchronizations on every GemNet forward. nn.Embedding
        # still fails closed if an invalid index reaches this layer.
        output = self.embeddings(atomic_numbers.long())
        if self.periodic_projection is not None:
            output = output + self.periodic_projection(
                self.periodic_table_features[atomic_numbers.long()]
            )
        return output


class MirageGemNetTDenoiser(GemNetTDenoiser):
    """MatterGen denoiser with a 102-state atom head."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fc_atom = nn.Linear(self.hidden_dim, NUM_MIRAGE_STATES)


def mask_mirage_logits(
    logits: torch.Tensor,
    x: ChemGraph | None = None,
    batch_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Permit NULL and legal task elements, but never emit corruption MASK."""

    if logits.shape[-1] != NUM_MIRAGE_STATES:
        raise ValueError("mirage sampler expected exactly 102 atom logits")
    keep = torch.zeros(
        (NUM_MIRAGE_STATES,), dtype=torch.bool, device=logits.device
    )
    keep[NULL_ATOM] = True
    keep[
        torch.as_tensor(
            list(SELECTED_ATOMIC_NUMBERS),
            dtype=torch.long,
            device=logits.device,
        )
    ] = True
    # MASK_ATOM remains false.
    return logits.masked_fill(~keep[None, :], -1e10)


def _mirage_wrapped_normal_loss(
    *,
    corruption,
    score_model_output: torch.Tensor,
    t: torch.Tensor,
    batch_idx: Optional[torch.LongTensor],
    batch_size: int,
    x: torch.Tensor,
    noisy_x: torch.Tensor,
    reduce: Literal["sum", "mean"],
    batch,
    **_,
) -> torch.Tensor:
    """MatterGen wrapped loss evaluated only on clean real atom slots."""

    _, std = corruption.marginal_prob(
        x=torch.zeros((x.shape[0], 1), device=t.device),
        t=t,
        batch_idx=batch_idx,
        batch=batch,
    )
    boundary = corruption.wrapping_boundary
    boundary = boundary * torch.eye(x.shape[-1], device=t.device)[None].expand(
        batch_size, -1, -1
    )
    target = (
        wrapped_normal_score(
            x=noisy_x,
            mean=x,
            wrapping_boundary=boundary,
            variance_diag=std.squeeze() ** 2,
            batch=batch_idx,
        )
        * std
    )
    losses = (target - score_model_output).square()
    real = (batch["atomic_numbers"] != NULL_ATOM).to(losses.dtype)
    losses = losses * real[:, None]
    # The production recipe uses reduce=sum.  For completeness, a mean divides
    # by real sites rather than all tensor slots.
    per_sample = aggregate_per_sample(
        losses, batch_idx, reduce="sum", batch_size=batch_size
    )
    if reduce == "mean":
        counts = aggregate_per_sample(
            real[:, None], batch_idx, reduce="sum", batch_size=batch_size
        ).clamp_min(1.0)
        per_sample = per_sample / counts
    return per_sample


def _mirage_d3pm_loss(
    *,
    corruption: Corruption,
    score_model_output: torch.Tensor,
    t: torch.Tensor,
    batch_idx: torch.LongTensor | None,
    batch_size: int,
    x: torch.Tensor,
    noisy_x: torch.Tensor,
    reduce: Literal["sum", "mean"],
    d3pm_hybrid_lambda: float = 0.01,
    null_type_weight: float = 1.0,
    **_,
) -> torch.Tensor:
    """D3PM loss with an explicit, preregisterable NULL contribution."""

    expanded_t = maybe_expand(
        to_discrete_time(t, N=corruption.N, T=corruption.T), batch_idx
    )
    metrics = compute_kl_reverse_process(
        corruption._to_zero_based(x.long()),
        expanded_t,
        diffusion=corruption.d3pm,
        log_space=True,
        denoise_fn=lambda targets, timestep: score_model_output,
        hybrid_lambda=d3pm_hybrid_lambda,
        x_t_plus_1=corruption._to_zero_based(noisy_x.long()),
    )
    node_loss = metrics.pop("loss")
    class_weight = torch.where(
        x.long() == NULL_ATOM,
        torch.as_tensor(
            null_type_weight, dtype=node_loss.dtype, device=node_loss.device
        ),
        torch.ones((), dtype=node_loss.dtype, device=node_loss.device),
    )
    node_loss = node_loss * class_weight
    return aggregate_per_sample(
        node_loss,
        batch_idx=batch_idx,
        reduce=reduce,
        batch_size=batch_size,
    )


class MirageMaterialsLoss(SummedFieldLoss):
    """Field-specific loss that does not confuse NULL slots with cell masking."""

    def __init__(
        self,
        reduce: Literal["sum", "mean"] = "sum",
        d3pm_hybrid_lambda: float = 0.01,
        null_type_weight: float = 0.5,
        weights: Optional[Dict[str, float]] = None,
    ):
        model_targets = {
            "pos": ModelTarget.score_times_std,
            "cell": ModelTarget.score_times_std,
            "atomic_numbers": ModelTarget.logits,
        }
        super().__init__(
            loss_fns={
                "pos": partial(_mirage_wrapped_normal_loss, reduce=reduce),
                "cell": partial(
                    denoising_score_matching,
                    reduce=reduce,
                    model_target=ModelTarget.score_times_std,
                ),
                "atomic_numbers": partial(
                    _mirage_d3pm_loss,
                    reduce=reduce,
                    d3pm_hybrid_lambda=d3pm_hybrid_lambda,
                    null_type_weight=float(null_type_weight),
                ),
            },
            model_targets=model_targets,
            weights=weights
            or {"cell": 1.0, "pos": 0.1, "atomic_numbers": 1.0},
        )
