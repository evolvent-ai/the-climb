"""Load only a completed, provenance-bearing, domain-matched dense prior."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch import Tensor

from .domain import Domain, json_digest

BGE_MODEL = "BAAI/bge-large-en-v1.5"
BGE_REVISION = "d4aa6901d3a41ba39fb536a557fa166f842b0e09"


def load_prior(
    path: Path, domain: Domain, applicability_path: Path | None = None
) -> Tensor:
    if applicability_path is not None:
        applicability = json.loads(applicability_path.read_text())
        if applicability.get("schema_version") != 1:
            raise ValueError("Unsupported semantic-prior applicability manifest")
        if (
            applicability["semantic_prior_sha256"]
            != hashlib.sha256(path.read_bytes()).hexdigest()
        ):
            raise ValueError(
                "Public semantic prior does not match its applicability manifest"
            )
        if applicability["parameter_specs_sha256"] != json_digest(
            domain.parameter_specs
        ):
            raise ValueError(
                "Semantic-prior applicability does not match the tuner's parameter specifications"
            )
    artifact = json.loads(path.read_text())
    if artifact.get("schema_version") != 1 or artifact.get("status") != "trained":
        raise ValueError("RATuner requires a completed trained semantic prior")
    if artifact.get("parameter_names") != domain.names or artifact.get(
        "contexts_sha256"
    ) != json_digest(domain.contexts):
        raise ValueError(
            "RATuner semantic prior does not match the frozen parameter documentation"
        )
    training = artifact["training"]
    if (
        training["method"] != "crag_in_batch_contrastive"
        or training["completed_epochs"] != 2
    ):
        raise ValueError(
            "RATuner prior must complete the two-epoch C-RAG contrastive recipe"
        )
    if training["base_model"] != BGE_MODEL or training["base_revision"] != BGE_REVISION:
        raise ValueError("RATuner prior must use the pinned BGE-large base")
    if (
        training["batch_size"] != 16
        or training["temperature"] != 0.05
        or training["max_sequence_length"] != 128
    ):
        raise ValueError("RATuner prior recipe differs from the frozen C-RAG settings")
    if not training["triplets_sha256"] or not training["model_sha256"]:
        raise ValueError(
            "RATuner prior lacks training-data or trained-weight provenance"
        )
    raw = artifact["embeddings"]
    if artifact.get("embeddings_sha256") != json_digest(raw):
        raise ValueError("RATuner semantic embedding checksum mismatch")
    embeddings = torch.tensor(raw, dtype=torch.float64)
    if (
        embeddings.shape != (len(domain.parameters), 1024)
        or not torch.isfinite(embeddings).all()
    ):
        raise ValueError(
            "RATuner prior requires finite 1024-dimensional BGE-large vectors"
        )
    if not torch.allclose(
        embeddings.norm(dim=1),
        torch.ones(len(embeddings), dtype=torch.float64),
        atol=1e-5,
    ):
        raise ValueError("RATuner document vectors must have unit norm")
    return embeddings
