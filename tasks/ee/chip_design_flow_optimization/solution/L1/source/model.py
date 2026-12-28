"""Independent implementation of RATuner's learned latent-space components.

The paper defines a document-conditioned causal encoder, a variational decoder,
and the posterior equations of a deep-kernel GP. Architecture and numerical
choices not specified by the paper are recorded in the accompanying provenance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelSettings:
    width: int = 32
    latent_dim: int = 32
    decoder_width: int = 128
    reconstruction_std: float = 0.1
    pretrain_samples: int = 10_000
    pretrain_epochs: int = 100
    pretrain_batch: int = 256
    fit_steps: int = 40
    learning_rate: float = 1e-3
    auxiliary_weight: float = 0.1

    def __post_init__(self) -> None:
        sizes = (
            self.width,
            self.latent_dim,
            self.decoder_width,
            self.pretrain_samples,
            self.pretrain_epochs,
            self.pretrain_batch,
            self.fit_steps,
        )
        if any(value < 1 for value in sizes):
            raise ValueError("RATuner model sizes and training counts must be positive")
        scales = (self.reconstruction_std, self.learning_rate, self.auxiliary_weight)
        if any(not math.isfinite(value) or value <= 0 for value in scales):
            raise ValueError(
                "RATuner loss scales and learning rate must be positive and finite"
            )


def stable_cholesky(matrix: Tensor) -> Tensor:
    """Retain numerical jitter, not a silent change to the GP's observations."""
    if not torch.isfinite(matrix).all():
        raise ValueError("GP covariance contains non-finite values")
    identity = torch.eye(matrix.shape[-1], dtype=matrix.dtype, device=matrix.device)
    for jitter in (1e-8, 1e-7, 1e-6, 1e-5, 1e-4):
        factor, info = torch.linalg.cholesky_ex(matrix + jitter * identity)
        if bool(torch.all(info == 0)):
            return factor
    raise ValueError("GP covariance is not positive definite within the jitter limit")


class CausalDocumentAttention(nn.Module):
    """Semantic queries/keys attend to values from this and earlier flow stages."""

    def __init__(self, document_dim: int, width: int, stages: Tensor):
        super().__init__()
        self.query = nn.Linear(document_dim, width, bias=False)
        self.key = nn.Linear(document_dim, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.attention_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.output_norm = nn.LayerNorm(width)
        self.register_buffer("allowed", stages[None, :] <= stages[:, None])

    def forward(self, tokens: Tensor, documents: Tensor) -> Tensor:
        scores = self.query(documents) @ self.key(documents).T
        scores = scores / math.sqrt(tokens.shape[-1])
        # The prose specifies zero downstream influence; normalize over allowed
        # keys. Literal matrix multiplication by the printed mask would violate it.
        attention = scores.masked_fill(~self.allowed, -torch.inf).softmax(dim=-1)
        hidden = self.attention_norm(tokens + attention @ self.value(tokens))
        return self.output_norm(hidden + self.feed_forward(hidden))


class RetrievalVAE(nn.Module):
    """Two-layer RCNet encoder and a two-linear-layer Gaussian VAE decoder."""

    def __init__(self, documents: Tensor, stages: Tensor, settings: ModelSettings):
        super().__init__()
        if documents.ndim != 2 or stages.shape != (len(documents),):
            raise ValueError(
                "One document embedding and stage are required per parameter"
            )
        if not torch.isfinite(documents).all():
            raise ValueError("Document embeddings must be finite")
        self.settings = settings
        self.register_buffer("documents", documents.clone())
        self.value_encoder = nn.Linear(1, settings.width)
        self.blocks = nn.ModuleList(
            CausalDocumentAttention(documents.shape[1], settings.width, stages)
            for _ in range(2)
        )
        self.mean = nn.Linear(len(documents) * settings.width, settings.latent_dim)
        self.log_variance = nn.Linear(
            len(documents) * settings.width, settings.latent_dim
        )
        self.decoder = nn.Sequential(
            nn.Linear(settings.latent_dim, settings.decoder_width),
            nn.GELU(),
            nn.Linear(settings.decoder_width, len(documents)),
            nn.Sigmoid(),
        )
        self.qor_head = nn.Sequential(
            nn.Linear(settings.latent_dim, settings.decoder_width),
            nn.GELU(),
            nn.Linear(settings.decoder_width, 3),
        )

    def tokens(self, values: Tensor) -> Tensor:
        tokens = self.value_encoder(values.unsqueeze(-1))
        for block in self.blocks:
            tokens = block(tokens, self.documents)
        return tokens

    def encode(self, values: Tensor) -> tuple[Tensor, Tensor]:
        tokens = self.tokens(values).flatten(start_dim=1)
        return self.mean(tokens), self.log_variance(tokens).clamp(-12, 6)

    def negative_elbo(self, values: Tensor, generator: torch.Generator) -> Tensor:
        mean, log_variance = self.encode(values)
        noise = torch.randn(mean.shape, generator=generator, dtype=mean.dtype)
        latent = mean + (0.5 * log_variance).exp() * noise
        reconstructed = self.decoder(latent)
        # Negative log Gaussian likelihood up to a fixed additive constant.
        reconstruction = (reconstructed - values).square().sum(dim=-1)
        reconstruction = reconstruction / (2 * self.settings.reconstruction_std**2)
        divergence = 0.5 * (mean.square() + log_variance.exp() - 1 - log_variance)
        return (reconstruction + divergence.sum(dim=-1)).mean()

    def pretrain(self, values: Tensor, generator: torch.Generator) -> list[float]:
        """Train on legal parameter vectors only; this consumes no EDA outcomes."""
        optimizer = torch.optim.Adam(self.parameters(), lr=self.settings.learning_rate)
        losses = []
        self.train()
        for _ in range(self.settings.pretrain_epochs):
            permutation = torch.randperm(len(values), generator=generator)
            total_loss = 0.0
            for indices in permutation.split(self.settings.pretrain_batch):
                optimizer.zero_grad(set_to_none=True)
                loss = self.negative_elbo(values[indices], generator)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 10)
                optimizer.step()
                total_loss += float(loss.detach()) * len(indices)
            losses.append(total_loss / len(values))
        self.eval()
        return losses


class DeepKernelGP(nn.Module):
    """Three independent Matérn-5/2 outputs over the jointly learned RCNet mean."""

    def __init__(self, encoder: RetrievalVAE):
        super().__init__()
        self.encoder = encoder
        dimensions = encoder.settings.latent_dim
        self.log_lengthscale = nn.Parameter(torch.zeros(3, dimensions))
        self.log_signal = nn.Parameter(torch.zeros(3))
        self.log_noise = nn.Parameter(torch.full((3,), -4.0))

    def kernel(self, left: Tensor, right: Tensor) -> Tensor:
        lengthscale = self.log_lengthscale.clamp(-5, 5).exp()
        differences = left[None, :, None, :] - right[None, None, :, :]
        distances = (differences / lengthscale[:, None, None, :]).square().sum(-1)
        distances = (distances + 1e-20).sqrt()
        scaled = math.sqrt(5) * distances
        correlation = (1 + scaled + scaled.square() / 3) * (-scaled).exp()
        return self.log_signal.clamp(-5, 5).exp()[:, None, None] * correlation

    def observation_covariance(self, latent: Tensor) -> Tensor:
        covariance = self.kernel(latent, latent)
        identity = torch.eye(len(latent), dtype=latent.dtype)
        return covariance + self.log_noise.clamp(-12, 1).exp()[:, None, None] * identity

    def fit(
        self, values: Tensor, standardized_outcomes: Tensor, generator: torch.Generator
    ) -> list[float]:
        optimizer = torch.optim.Adam(
            self.parameters(), lr=self.encoder.settings.learning_rate
        )
        losses = []
        self.train()
        for _ in range(self.encoder.settings.fit_steps):
            optimizer.zero_grad(set_to_none=True)
            latent, _ = self.encoder.encode(values)
            factor = stable_cholesky(self.observation_covariance(latent))
            target = standardized_outcomes.T.unsqueeze(-1)
            alpha = torch.cholesky_solve(target, factor)
            data_fit = 0.5 * (target * alpha).sum()
            complexity = factor.diagonal(dim1=-2, dim2=-1).log().sum()
            marginal_loss = (data_fit + complexity) / len(values)
            reconstruction = self.encoder.negative_elbo(values, generator)
            prediction = F.mse_loss(
                self.encoder.qor_head(latent), standardized_outcomes
            )
            loss = marginal_loss + self.encoder.settings.auxiliary_weight * (
                reconstruction + prediction
            )
            if not torch.isfinite(loss):
                raise ValueError("RATuner joint training loss is not finite")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 10)
            optimizer.step()
            losses.append(float(loss.detach()))
        self.eval()
        return losses

    @torch.no_grad()
    def sample_posterior(
        self,
        values: Tensor,
        standardized_outcomes: Tensor,
        candidates: Tensor,
        generator: torch.Generator,
    ) -> Tensor:
        """Draw a correlated function path, not independent pointwise error bars."""
        latent, _ = self.encoder.encode(values)
        proposed, _ = self.encoder.encode(candidates)
        factor = stable_cholesky(self.observation_covariance(latent))
        cross = self.kernel(latent, proposed)
        alpha = torch.cholesky_solve(standardized_outcomes.T.unsqueeze(-1), factor)
        mean = (cross.transpose(-1, -2) @ alpha).squeeze(-1)
        projected = torch.linalg.solve_triangular(factor, cross, upper=False)
        covariance = (
            self.kernel(proposed, proposed) - projected.transpose(-1, -2) @ projected
        )
        covariance = 0.5 * (covariance + covariance.transpose(-1, -2))
        posterior_factor = stable_cholesky(covariance)
        noise = torch.randn(
            3, len(candidates), 1, generator=generator, dtype=mean.dtype
        )
        return (mean + (posterior_factor @ noise).squeeze(-1)).T
