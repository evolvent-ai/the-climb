"""Translation-quotient torus flow for MatterGen fractional coordinates."""

from __future__ import annotations

from functools import partial
from itertools import product
from typing import Dict, Literal, Optional

import torch
from torch_scatter import scatter

from mattergen.diffusion.corruption.multi_corruption import apply
from mattergen.diffusion.corruption.sde_lib import SDE
from mattergen.diffusion.diffusion_module import DiffusionModule
from mattergen.diffusion.losses import SummedFieldLoss
from mattergen.diffusion.model_target import ModelTarget
from mattergen.diffusion.model_utils import convert_model_out_to_score
from mattergen.diffusion.sampling.predictors import Predictor
from mattergen.diffusion.training.field_loss import (
    aggregate_per_sample,
    d3pm_loss,
    denoising_score_matching,
)

from crystalgen_l3.mirage import (
    NULL_ATOM,
    _mirage_d3pm_loss,
)


def wrap_half(value: torch.Tensor) -> torch.Tensor:
    """Map a fractional displacement to the half-open shortest-image cell."""

    return torch.remainder(value + 0.5, 1.0) - 0.5


_METRIC_27_SHIFTS = (
    (0, 0, 0),
    *(
        shift
        for shift in product((-1, 0, 1), repeat=3)
        if shift != (0, 0, 0)
    ),
)


def lattice_metric_27_displacement(
    delta: torch.Tensor,
    cell: torch.Tensor,
    batch_idx: torch.LongTensor,
) -> torch.Tensor:
    """Choose a local lattice-metric periodic image for each displacement.

    Fractional row vectors map to Cartesian vectors as ``delta @ cell``.
    Starting from the half-open componentwise image, this function searches
    the 27 neighboring integer shifts under ``G = cell @ cell.T``.  The
    center candidate is listed first so exact metric ties retain the original
    half-open representative; all remaining ties follow a fixed lexicographic
    order.

    This is deliberately a bounded 27-neighbor approximation rather than a
    claim to solve the unrestricted closest-vector problem.
    """

    if delta.ndim != 2 or delta.shape[1] != 3:
        raise ValueError("metric-27 displacement must have shape [N, 3]")
    if cell.ndim != 3 or cell.shape[1:] != (3, 3):
        raise ValueError("metric-27 cell must have shape [B, 3, 3]")
    if batch_idx.ndim != 1 or batch_idx.shape[0] != delta.shape[0]:
        raise ValueError("metric-27 batch index must have one entry per node")

    # floor(d + 1/2) gives the same half-open center as wrap_half without
    # relying on round-to-even behavior at exact half-cell boundaries.
    center = torch.floor(delta + 0.5)
    shifts = delta.new_tensor(_METRIC_27_SHIFTS)
    candidates = (
        delta[:, None, :]
        - center[:, None, :]
        - shifts[None, :, :]
    )
    node_cell = cell.to(dtype=delta.dtype, device=delta.device)[batch_idx]
    cartesian = torch.einsum("nsi,nij->nsj", candidates, node_cell)
    squared_distance = cartesian.square().sum(dim=-1)
    best = squared_distance.argmin(dim=1)
    rows = torch.arange(delta.shape[0], device=delta.device)
    return candidates[rows, best]


def project_translation_gauge(
    velocity: torch.Tensor,
    batch_idx: torch.LongTensor,
    batch_size: int,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Remove global translation, optionally using physical occupancy weights."""

    if weights is None:
        mean = scatter(
            velocity,
            batch_idx,
            dim=0,
            dim_size=batch_size,
            reduce="mean",
        )
    else:
        weights = weights.to(dtype=velocity.dtype, device=velocity.device)
        if weights.ndim == 1:
            weights = weights[:, None]
        if weights.shape != (velocity.shape[0], 1):
            raise ValueError("gauge weights must have one scalar per node")
        numerator = scatter(
            velocity * weights,
            batch_idx,
            dim=0,
            dim_size=batch_size,
            reduce="sum",
        )
        denominator = scatter(
            weights,
            batch_idx,
            dim=0,
            dim_size=batch_size,
            reduce="sum",
        )
        weighted_mean = numerator / denominator.clamp_min(1e-6)
        # At sampling time an early atom head may predict an almost all-NULL
        # graph.  Fall back to the slot gauge instead of amplifying noise.
        slot_mean = scatter(
            velocity,
            batch_idx,
            dim=0,
            dim_size=batch_size,
            reduce="mean",
        )
        mean = torch.where(denominator > 1e-6, weighted_mean, slot_mean)
    return velocity - mean[batch_idx]


class QuotientTorusFlowCorruption(SDE):
    """Linear geodesic interpolation from data to a uniform torus base."""

    T = 1.0

    def sample_marginal_with_velocity(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        batch_idx: torch.LongTensor,
        batch,
        project_gauge: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        base = torch.rand_like(x)
        velocity = wrap_half(base - x)
        if project_gauge:
            velocity = project_translation_gauge(
                velocity, batch_idx, batch.get_batch_size()
            )
        noisy = torch.remainder(x + t[batch_idx, None] * velocity, 1.0)
        return noisy, velocity

    def sample_marginal(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        batch_idx=None,
        batch=None,
    ) -> torch.Tensor:
        if batch_idx is None or batch is None:
            raise ValueError("quotient flow requires graph batch indices")
        return self.sample_marginal_with_velocity(
            x=x, t=t, batch_idx=batch_idx, batch=batch
        )[0]

    def prior_sampling(
        self,
        shape,
        conditioning_data=None,
        batch_idx=None,
    ) -> torch.Tensor:
        device = (
            conditioning_data["num_atoms"].device
            if conditioning_data is not None
            else None
        )
        return torch.rand(shape, device=device)

    def prior_logp(self, z, batch_idx=None, batch=None):
        # Haar-uniform density on the unit torus is one, hence log p = 0.
        if batch_idx is None:
            return torch.zeros(
                (z.shape[0],), dtype=z.dtype, device=z.device
            )
        batch_size = (
            int(batch.get_batch_size())
            if batch is not None
            else int(batch_idx.max()) + 1
        )
        return torch.zeros(
            (batch_size,), dtype=z.dtype, device=z.device
        )

    # These methods make the corruption a complete SDE object.  The custom
    # diffusion module and predictor do not convert its velocity into a score.
    def marginal_prob(self, x, t, batch_idx=None, batch=None):
        mean = x
        std = torch.ones_like(x)
        return mean, std

    def sde(self, x, t, batch_idx=None, batch=None):
        return torch.zeros_like(x), torch.ones_like(x)


class LatticeMetric27TorusFlowCorruption(QuotientTorusFlowCorruption):
    """Torus flow whose training coupling uses 27 metric-neighbor images."""

    def sample_marginal_with_velocity(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        batch_idx: torch.LongTensor,
        batch,
        project_gauge: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        base = torch.rand_like(x)
        velocity = lattice_metric_27_displacement(
            base - x,
            batch["cell"],
            batch_idx,
        )
        if project_gauge:
            velocity = project_translation_gauge(
                velocity, batch_idx, batch.get_batch_size()
            )
        noisy = torch.remainder(
            x + t[batch_idx, None] * velocity, 1.0
        )
        return noisy, velocity


class QuotientTorusFlowDiffusionModule(DiffusionModule):
    """MatterGen multi-field module with a velocity target for `pos`."""

    def _corrupt_batch(self, batch):
        t = self.sample_timesteps(batch)
        updates = {}
        flow_target = None
        batch_indices = self.corruption._get_batch_indices(batch)
        for field, corruption in self.corruption.corruptions.items():
            if field == "pos":
                if not isinstance(
                    corruption, QuotientTorusFlowCorruption
                ):
                    raise TypeError("pos corruption is not quotient torus flow")
                updates[field], flow_target = (
                    corruption.sample_marginal_with_velocity(
                        x=batch[field],
                        t=t,
                        batch_idx=batch_indices[field],
                        batch=batch,
                        # Mirage NULL coordinates are semantically absent.
                        # Keep the raw path here and choose a physical,
                        # occupancy-weighted gauge in its loss and sampler.
                        project_gauge=("lattice_num_atoms" not in batch),
                    )
                )
            else:
                updates[field] = corruption.sample_marginal(
                    x=batch[field],
                    t=t,
                    batch_idx=batch_indices[field],
                    batch=batch,
                )
        if flow_target is None:
            raise RuntimeError("quotient flow produced no coordinate target")
        return batch.replace(
            **updates, quotient_pos_velocity=flow_target
        ), t

    def score_fn(self, x, t):
        model_out = self.model(x, t)
        batch_indices = self.corruption._get_batch_indices(x)
        converted = {}
        for field, corruption in self.corruption.corruptions.items():
            if field == "pos":
                velocity = model_out[field]
                occupancy = None
                if "lattice_num_atoms" in x:
                    atom_logits = model_out["atomic_numbers"]
                    occupancy = 1.0 - torch.softmax(
                        atom_logits.float(), dim=-1
                    )[:, NULL_ATOM]
                converted[field] = project_translation_gauge(
                    velocity,
                    batch_indices[field],
                    x.get_batch_size(),
                    weights=occupancy,
                )
            elif field in self.corruption.sdes:
                converted[field] = convert_model_out_to_score(
                    model_target=self.model_targets[field],
                    sde=corruption,
                    model_out=model_out[field],
                    batch_idx=batch_indices[field],
                    t=t,
                    batch=x,
                )
            else:
                converted[field] = model_out[field]
        return model_out.replace(**converted)


class QuotientTorusFlowMaterialsLoss:
    """Joint A/X/L objective with a torus velocity coordinate term."""

    def __init__(
        self,
        reduce: Literal["sum", "mean"] = "sum",
        d3pm_hybrid_lambda: float = 0.01,
        weights: Optional[Dict[str, float]] = None,
    ):
        self.reduce = reduce
        self.d3pm_hybrid_lambda = float(d3pm_hybrid_lambda)
        self.loss_weights = weights or {
            "cell": 1.0,
            "pos": 0.1,
            "atomic_numbers": 1.0,
        }
        self.model_targets = {
            "pos": ModelTarget.score_times_std,
            "cell": ModelTarget.score_times_std,
            "atomic_numbers": ModelTarget.logits,
        }

    def __call__(
        self,
        *,
        multi_corruption,
        batch,
        noisy_batch,
        score_model_output,
        t,
        node_is_unmasked=None,
    ):
        batch_size = batch.get_batch_size()
        pos_batch = batch.get_batch_idx("pos")
        pred_velocity = project_translation_gauge(
            score_model_output["pos"], pos_batch, batch_size
        )
        target_velocity = noisy_batch["quotient_pos_velocity"]
        pos_per_sample = aggregate_per_sample(
            (pred_velocity - target_velocity).square(),
            batch_idx=pos_batch,
            reduce=self.reduce,
            batch_size=batch_size,
        )
        cell_per_sample = denoising_score_matching(
            corruption=multi_corruption.corruptions["cell"],
            score_model_output=score_model_output["cell"],
            t=t,
            batch_idx=batch.get_batch_idx("cell"),
            batch_size=batch_size,
            x=batch["cell"],
            noisy_x=noisy_batch["cell"],
            reduce=self.reduce,
            batch=batch,
            model_target=ModelTarget.score_times_std,
        )
        atom_per_sample = d3pm_loss(
            corruption=multi_corruption.corruptions["atomic_numbers"],
            score_model_output=score_model_output["atomic_numbers"],
            t=t,
            batch_idx=batch.get_batch_idx("atomic_numbers"),
            batch_size=batch_size,
            x=batch["atomic_numbers"],
            noisy_x=noisy_batch["atomic_numbers"],
            reduce=self.reduce,
            d3pm_hybrid_lambda=self.d3pm_hybrid_lambda,
        )
        losses = {
            "pos": pos_per_sample,
            "cell": cell_per_sample,
            "atomic_numbers": atom_per_sample,
        }
        total = torch.stack(
            [
                self.loss_weights[field] * losses[field]
                for field in ("cell", "pos", "atomic_numbers")
            ],
            dim=0,
        ).sum(dim=0)
        return total.mean(), {
            field: value.mean() for field, value in losses.items()
        }


class MirageQuotientTorusFlowMaterialsLoss:
    """Quotient-torus coordinate flow with Mirage's NULL-aware losses."""

    def __init__(
        self,
        reduce: Literal["sum", "mean"] = "sum",
        d3pm_hybrid_lambda: float = 0.01,
        null_type_weight: float = 0.5,
        weights: Optional[Dict[str, float]] = None,
    ):
        self.reduce = reduce
        self.d3pm_hybrid_lambda = float(d3pm_hybrid_lambda)
        self.null_type_weight = float(null_type_weight)
        self.loss_weights = weights or {
            "cell": 1.0,
            "pos": 0.1,
            "atomic_numbers": 1.0,
        }
        self.model_targets = {
            "pos": ModelTarget.score_times_std,
            "cell": ModelTarget.score_times_std,
            "atomic_numbers": ModelTarget.logits,
        }

    def __call__(
        self,
        *,
        multi_corruption,
        batch,
        noisy_batch,
        score_model_output,
        t,
        node_is_unmasked=None,
    ):
        batch_size = batch.get_batch_size()
        pos_batch = batch.get_batch_idx("pos")
        real = (batch["atomic_numbers"] != NULL_ATOM).to(
            score_model_output["pos"].dtype
        )
        pred_velocity = project_translation_gauge(
            score_model_output["pos"],
            pos_batch,
            batch_size,
            weights=real,
        )
        target_velocity = project_translation_gauge(
            noisy_batch["quotient_pos_velocity"],
            pos_batch,
            batch_size,
            weights=real,
        )
        pos_node_loss = (
            (pred_velocity - target_velocity).square() * real[:, None]
        )
        pos_per_sample = aggregate_per_sample(
            pos_node_loss,
            batch_idx=pos_batch,
            reduce="sum",
            batch_size=batch_size,
        )
        if self.reduce == "mean":
            real_counts = aggregate_per_sample(
                real[:, None],
                batch_idx=pos_batch,
                reduce="sum",
                batch_size=batch_size,
            ).clamp_min(1.0)
            pos_per_sample = pos_per_sample / real_counts
        cell_per_sample = denoising_score_matching(
            corruption=multi_corruption.corruptions["cell"],
            score_model_output=score_model_output["cell"],
            t=t,
            batch_idx=batch.get_batch_idx("cell"),
            batch_size=batch_size,
            x=batch["cell"],
            noisy_x=noisy_batch["cell"],
            reduce=self.reduce,
            batch=batch,
            model_target=ModelTarget.score_times_std,
        )
        atom_per_sample = _mirage_d3pm_loss(
            corruption=multi_corruption.corruptions["atomic_numbers"],
            score_model_output=score_model_output["atomic_numbers"],
            t=t,
            batch_idx=batch.get_batch_idx("atomic_numbers"),
            batch_size=batch_size,
            x=batch["atomic_numbers"],
            noisy_x=noisy_batch["atomic_numbers"],
            reduce=self.reduce,
            d3pm_hybrid_lambda=self.d3pm_hybrid_lambda,
            null_type_weight=self.null_type_weight,
        )
        losses = {
            "pos": pos_per_sample,
            "cell": cell_per_sample,
            "atomic_numbers": atom_per_sample,
        }
        total = torch.stack(
            [
                self.loss_weights[field] * losses[field]
                for field in ("cell", "pos", "atomic_numbers")
            ],
            dim=0,
        ).sum(dim=0)
        return total.mean(), {
            field: value.mean() for field, value in losses.items()
        }


class QuotientTorusFlowPredictor(Predictor):
    """Backward Euler integration of the learned torus velocity."""

    def update_given_score(
        self,
        *,
        x: torch.Tensor,
        t: torch.Tensor,
        dt: torch.Tensor,
        batch_idx: torch.LongTensor,
        score: torch.Tensor,
        batch=None,
    ):
        # DiffusionModule.score_fn already chooses the appropriate slot or
        # occupancy-weighted quotient representative.
        mean = torch.remainder(x + dt * score, 1.0)
        return mean, mean

    @classmethod
    def is_compatible(cls, corruption: Corruption) -> bool:
        return isinstance(corruption, QuotientTorusFlowCorruption)
