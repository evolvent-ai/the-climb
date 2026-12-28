"""RATuner optimization loop over the task's trusted evaluator broker."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypedDict, cast

import torch
from torch import Tensor

from .domain import Configuration, Domain, DomainSpec, json_digest
from .model import DeepKernelGP, ModelSettings, RetrievalVAE
from .prior import load_prior


class Record(TypedDict):
    job_id: str
    canonical_config: Configuration
    status: str
    metrics: dict[str, float] | None


class Remaining(TypedDict):
    wall_sec: float
    grt: int
    post_route: int
    slots: int


class Evaluator(Protocol):
    domain: DomainSpec
    seed: int
    baseline: dict[str, float]
    source_dir: Path

    def evaluate(
        self, configs: list[Configuration], fidelity: str = "post_route"
    ) -> list[str]: ...

    def wait(self, job_ids: list[str] | None = None) -> list[Record]: ...

    def remaining(self) -> Remaining: ...


@dataclass(frozen=True)
class SearchSettings:
    initial_samples: int = 8
    candidate_pool: int = 128
    region_radius: float = 0.25
    scalarization_augmentation: float = 0.05


class RATuner:
    def __init__(
        self,
        domain: Domain,
        documents: Tensor,
        baseline: dict[str, float],
        seed: int,
        model_settings: ModelSettings,
        search_settings: SearchSettings,
    ):
        self.domain = domain
        self.settings = search_settings
        if search_settings.initial_samples < 2 or search_settings.candidate_pool < 2:
            raise ValueError(
                "RATuner needs at least two initialization samples and candidates"
            )
        if not 0 < search_settings.region_radius <= 1:
            raise ValueError("RATuner local search radius must lie in (0, 1]")
        self.baseline = torch.tensor(
            [baseline[key] for key in ("delay_ns", "power_mw", "area_um2")],
            dtype=torch.float64,
        )
        if not torch.isfinite(self.baseline).all() or (self.baseline <= 0).any():
            raise ValueError(
                "RATuner requires a positive finite three-objective baseline"
            )
        self.generator = torch.Generator().manual_seed(seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.model = RetrievalVAE(documents, domain.stages, model_settings).double()
            self.surrogate = DeepKernelGP(self.model).double()
        pretrain_values = domain.sample(model_settings.pretrain_samples, self.generator)
        self.model.pretrain(pretrain_values, self.generator)
        self.observations: list[tuple[Configuration, Tensor]] = []
        self.issued: set[str] = set()

    def _unseen(self, values: Tensor) -> list[Configuration]:
        candidates: dict[str, Configuration] = {}
        for configuration in self.domain.decode(values):
            identity = json_digest(configuration)
            if identity not in self.issued:
                candidates[identity] = configuration
        return list(candidates.values())

    def _initial(self, count: int) -> list[Configuration]:
        for _ in range(20):
            candidates = self._unseen(
                self.domain.sample(max(2 * count, 16), self.generator)
            )
            if len(candidates) >= count:
                return candidates[:count]
        raise RuntimeError("RATuner could not draw an unseen initialization batch")

    def _scalarize(self, outcomes: Tensor, weights: Tensor, ideal: Tensor) -> Tensor:
        weighted = (outcomes - ideal) * weights
        return weighted.max(
            dim=1
        ).values + self.settings.scalarization_augmentation * weighted.sum(dim=1)

    def ask(self, count: int) -> list[Configuration]:
        if count <= 0:
            return []
        if len(self.observations) < self.settings.initial_samples:
            selected = self._initial(
                min(count, self.settings.initial_samples - len(self.observations))
            )
        else:
            values = self.domain.encode(
                [configuration for configuration, _ in self.observations]
            )
            outcomes = torch.stack([outcome for _, outcome in self.observations])
            location = outcomes.mean(dim=0)
            scale = outcomes.std(dim=0).clamp_min(1.0)
            standardized = (outcomes - location) / scale
            self.surrogate.fit(values, standardized, self.generator)
            # The paper leaves the multi-objective TS scalarization unspecified.
            # A fresh Dirichlet direction gives augmented Tchebycheff TS rather
            # than silently changing the published acquisition to expected HV.
            weights = (
                -torch.rand(3, generator=self.generator, dtype=torch.float64)
                .clamp_min(1e-12)
                .log()
            )
            weights = weights / weights.sum()
            ideal = outcomes.min(dim=0).values
            center = values[self._scalarize(outcomes, weights, ideal).argmin()]
            selected_pool: dict[str, Configuration] = {}
            for _ in range(8):
                noise = (
                    2
                    * torch.rand(
                        self.settings.candidate_pool,
                        len(center),
                        generator=self.generator,
                        dtype=torch.float64,
                    )
                    - 1
                )
                relaxed = (center + self.settings.region_radius * noise).clamp(0, 1)
                with torch.no_grad():
                    latent, log_variance = self.model.encode(relaxed)
                    # Decode a variational sample: all acquired configurations
                    # pass through the learned decoder described in the paper.
                    perturbation = torch.randn(
                        latent.shape, generator=self.generator, dtype=latent.dtype
                    )
                    decoded = self.model.decoder(
                        latent + (0.5 * log_variance).exp() * perturbation
                    )
                for candidate in self._unseen(decoded):
                    selected_pool[json_digest(candidate)] = candidate
                if len(selected_pool) >= max(count, self.settings.candidate_pool):
                    break
            if len(selected_pool) < count:
                raise RuntimeError(
                    "RATuner decoder produced too few distinct unseen configurations"
                )
            candidates = list(selected_pool.values())[
                : max(count, self.settings.candidate_pool)
            ]
            candidate_values = self.domain.encode(candidates)
            sampled = self.surrogate.sample_posterior(
                values, standardized, candidate_values, self.generator
            )
            sampled_outcomes = sampled * scale + location
            indices = self._scalarize(sampled_outcomes, weights, ideal).argsort()[
                :count
            ]
            selected = [candidates[int(index)] for index in indices]
        self.issued.update(json_digest(configuration) for configuration in selected)
        return selected

    def tell(self, record: Record) -> None:
        configuration = record["canonical_config"]
        if json_digest(configuration) not in self.issued:
            raise ValueError(
                "Evaluator returned a configuration that RATuner did not submit"
            )
        metrics = record["metrics"]
        if record["status"] == "ok" and metrics is not None:
            raw = torch.tensor(
                [metrics[key] for key in ("delay_ns", "power_mw", "area_um2")],
                dtype=torch.float64,
            )
            if not torch.isfinite(raw).all() or (raw <= 0).any():
                raise ValueError(
                    "Successful evaluator record has invalid physical metrics"
                )
            normalized = 100 * raw / self.baseline
        else:
            normalized = torch.full((3,), 150.0, dtype=torch.float64)
        self.observations.append((configuration, normalized))


def tune(config: dict[str, object], evaluator: Evaluator) -> None:
    """Run from a clean state; full post-route calls are RATuner's only fidelity.

    The published RATuner method does not specify low-fidelity screening. The
    shared broker offers global-route measurements to methods that use them;
    this human implementation does not add a new fidelity policy.
    """
    domain = Domain(evaluator.domain)
    prior_path = Path(cast(str, config["semantic_prior_path"]))
    if not prior_path.is_absolute():
        prior_path = evaluator.source_dir / prior_path
    documents = load_prior(
        prior_path, domain, prior_path.with_name("semantic_prior_applicability.json")
    )
    model_settings = ModelSettings(
        **cast(dict[str, int | float], config.get("model", {}))
    )
    search_settings = SearchSettings(
        **cast(dict[str, int | float], config.get("search", {}))
    )
    threads = int(cast(int, config.get("threads", 1)))
    if threads < 1:
        raise ValueError("RATuner CPU thread count must be positive")
    torch.set_num_threads(threads)
    tuner = RATuner(
        domain,
        documents,
        evaluator.baseline,
        evaluator.seed,
        model_settings,
        search_settings,
    )
    while True:
        remaining = evaluator.remaining()
        count = min(remaining["slots"], remaining["post_route"])
        if remaining["wall_sec"] <= 0 or count <= 0:
            return
        candidates = tuner.ask(count)
        pending = set(evaluator.evaluate(candidates, fidelity="post_route"))
        if not pending:
            return
        while pending:
            records = evaluator.wait(sorted(pending))
            if not records:
                return
            for record in records:
                if record["job_id"] not in pending:
                    raise ValueError(
                        "Evaluator returned an unexpected or duplicate completed job"
                    )
                pending.remove(record["job_id"])
                tuner.tell(record)
