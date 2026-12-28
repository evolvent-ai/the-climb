"""Public development generators for FrontierStats Problem 7."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator

import numpy as np

SCIENTIFIC_LEVEL = 3
SCALES = ("small", "medium", "large")
SEARCH_BUDGETS = (4,)

_LEVEL_FAMILIES = {
    1: (
        ("dev_er_null_sparse", "er", "null"),
        ("dev_er_null_dense", "er", "null"),
        ("dev_er_connected_dense", "er", "dense"),
    ),
    2: (
        ("dev_expected_degree_null", "expected_degree", "null"),
        ("dev_dcbm_null", "dcbm", "null"),
        ("dev_expected_degree_connected_dense", "expected_degree", "dense"),
        ("dev_dcbm_connected_clique", "dcbm", "clique"),
    ),
    3: (
        ("dev_expected_degree_null", "expected_degree", "null"),
        ("dev_dcbm_null", "dcbm", "null"),
        ("dev_expected_degree_connected_dense", "expected_degree", "dense"),
        ("dev_dcbm_connected_clique", "dcbm", "clique"),
        ("dev_dcbm_shifted_block", "dcbm", "shifted_block"),
    ),
}
PUBLIC_FAMILIES = _LEVEL_FAMILIES[SCIENTIFIC_LEVEL]

_SCALE_RANGE = {
    1: {"small": (48, 65), "medium": (72, 97), "large": (104, 137)},
    2: {"small": (56, 73), "medium": (88, 121), "large": (136, 177)},
    3: {"small": (64, 89), "medium": (104, 145), "large": (160, 225)},
}


def _case_seed(root: int, family: str, replicate: int, purpose: str) -> int:
    payload = f"frontierstats-p7-public-l{SCIENTIFIC_LEVEL}:{root}:{purpose}:{family}:{replicate}"
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big")


def _background(
    rng: np.random.Generator, n: int, kind: str, family: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    # L1/L2 are graph-only.  L3 exposes exactly one preregistered scalar
    # attribute channel; it is auxiliary and never defines the support.
    attributes = (
        rng.normal(size=(n, 1))
        if SCIENTIFIC_LEVEL == 3
        else np.empty((n, 0), dtype=np.float64)
    )
    groups = np.zeros(n, dtype=int)
    if kind == "er":
        average_degree = 5.0 if "sparse" in family else 8.0
        probability = min(0.24, average_degree / max(n - 1, 1))
        probabilities = np.full((n, n), probability)
    elif kind == "expected_degree":
        weights = np.exp(rng.normal(scale=0.48, size=n))
        target_degree = float(rng.uniform(7.0, 11.0))
        probabilities = (
            target_degree * np.outer(weights, weights) / max(np.sum(weights), 1.0)
        )
        probabilities = np.clip(probabilities, 0.0, 0.45)
        probability = float(np.mean(probabilities[np.triu_indices(n, 1)]))
    elif kind == "dcbm":
        groups = rng.integers(0, 3, size=n)
        weights = np.exp(rng.normal(scale=0.35, size=n))
        base = float(rng.uniform(5.5, 8.0)) / max(n - 1, 1)
        block = np.where(groups[:, None] == groups[None, :], 2.2, 0.65)
        probabilities = np.clip(base * block * np.outer(weights, weights), 0.0, 0.55)
        probability = float(np.mean(probabilities[np.triu_indices(n, 1)]))
    else:
        raise ValueError(f"unsupported background kind: {kind}")
    adjacency = _sample_adjacency(rng, probabilities)
    return adjacency, attributes, groups, probability, probabilities


def _sample_adjacency(
    rng: np.random.Generator, probabilities: np.ndarray
) -> np.ndarray:
    upper = np.triu(rng.random(probabilities.shape) < probabilities, 1)
    return (upper | upper.T).astype(np.int8)


def _dyad_masks(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    selection_upper = np.triu(rng.random((n, n)) < 0.5, 1)
    selection = selection_upper | selection_upper.T
    inference = ~selection
    np.fill_diagonal(inference, False)
    return selection, inference


def _plant(
    rng: np.random.Generator,
    adjacency: np.ndarray,
    attributes: np.ndarray,
    groups: np.ndarray,
    plant: str,
    signal_multiplier: float,
) -> tuple[list[int], float]:
    n = len(adjacency)
    if plant == "null":
        return [], 0.0
    size = int(np.clip(round(1.55 * math.sqrt(n)), 8, max(8, n // 3)))
    if plant == "shifted_block" and len(set(groups.tolist())) > 1:
        candidates = np.flatnonzero(
            groups == int(rng.integers(0, int(groups.max()) + 1))
        )
        if len(candidates) < size:
            candidates = np.arange(n)
        support = rng.choice(candidates, size=min(size, len(candidates)), replace=False)
    else:
        support = rng.choice(n, size=size, replace=False)
    support = np.asarray(support, dtype=int)
    existing_density = float(
        np.mean(adjacency[np.ix_(support, support)][np.triu_indices(len(support), 1)])
    )
    boundary = math.sqrt(
        max(existing_density, 0.02) * math.log(max(n, 3)) / max(size, 2)
    )
    if plant == "clique":
        target_probability = 1.0
    else:
        target_probability = min(
            0.88, existing_density + 1.45 * signal_multiplier * boundary
        )
    for position, u in enumerate(support):
        for v in support[position + 1 :]:
            if rng.random() < target_probability:
                adjacency[u, v] = adjacency[v, u] = 1
    # The alternative family is connected-support by construction.  The
    # randomized path is part of the planted signal, not a hidden geometry.
    path = support.copy()
    rng.shuffle(path)
    for u, v in zip(path[:-1], path[1:], strict=True):
        adjacency[u, v] = adjacency[v, u] = 1
    if SCIENTIFIC_LEVEL == 3:
        attributes[support, 0] += 0.45 * signal_multiplier
    return sorted(int(value) for value in support), float(signal_multiplier)


def generate_case(
    seed: int,
    family: tuple[str, str, str],
    scale: str = "medium",
    search_budget: int = 4,
    signal_band: str = "boundary",
) -> tuple[dict, dict]:
    if (
        family not in PUBLIC_FAMILIES
        or scale not in SCALES
        or search_budget not in SEARCH_BUDGETS
    ):
        raise ValueError("unknown public family configuration")
    rng = np.random.default_rng(seed)
    name, background_kind, plant_kind = family
    low, high = _SCALE_RANGE[SCIENTIFIC_LEVEL][scale]
    n = int(rng.integers(low, high))
    adjacency, attributes, groups, edge_probability, probabilities = _background(
        rng, n, background_kind, name
    )
    multiplier = {"below": 0.78, "boundary": 1.0, "above": 1.28}[signal_band]
    planted, signal_strength = _plant(
        rng, adjacency, attributes, groups, plant_kind, multiplier
    )
    inference_mask_seed = int(rng.integers(0, 2**63))
    selection_mask, inference_mask = _dyad_masks(n, inference_mask_seed)
    selection_adjacency = adjacency * selection_mask
    inference_adjacency = adjacency * inference_mask
    background_replicates = [
        _sample_adjacency(rng, probabilities) * selection_mask for _ in range(8)
    ]
    calibration_background_replicates = [
        _sample_adjacency(rng, probabilities) * inference_mask for _ in range(8)
    ]
    edges = [
        [int(u), int(v)]
        for u, v in zip(*np.where(np.triu(selection_adjacency, 1) == 1), strict=True)
    ]
    instance = {
        "n": n,
        "edges": edges,
        "inference_edges": [
            [int(u), int(v)]
            for u, v in zip(
                *np.where(np.triu(inference_adjacency, 1) == 1), strict=True
            )
        ],
        "selection_mask_seed": inference_mask_seed,
        "calibration_seed": int(rng.integers(0, 2**63)),
        "background_edges": [
            [
                [int(u), int(v)]
                for u, v in zip(*np.where(np.triu(replicate, 1) == 1), strict=True)
            ]
            for replicate in background_replicates
        ],
        "calibration_background_edges": [
            [
                [int(u), int(v)]
                for u, v in zip(*np.where(np.triu(replicate, 1) == 1), strict=True)
            ]
            for replicate in calibration_background_replicates
        ],
        "attributes": attributes.round(8).tolist(),
        "alpha": 0.10,
        "search_budget": int(search_budget),
        "calibration_mode": "conditional_randomization",
        "known_edge_probability": None,
    }
    truth = {
        "stratum": name,
        "family_id": name,
        "scale": scale,
        "budget_tier": str(search_budget),
        "signal_band": "null" if not planted else signal_band,
        "signal_strength": signal_strength,
        "background_kind": background_kind,
        "plant_kind": plant_kind,
        "is_null": int(not planted),
        "planted": planted,
        "dataset_id": f"public:{name}:{scale}:{seed}",
        "stability_only": False,
    }
    return instance, truth


def iter_suite(root_seed: int, reps_per_family: int) -> Iterator[dict]:
    if reps_per_family < 1:
        raise ValueError("reps_per_family must be positive")
    descriptors = [
        (family, replicate)
        for family in PUBLIC_FAMILIES
        for replicate in range(reps_per_family)
    ]
    rng = np.random.default_rng(
        _case_seed(root_seed, "order", reps_per_family, "public")
    )
    rng.shuffle(descriptors)
    for family, replicate in descriptors:
        scale = SCALES[replicate % len(SCALES)]
        budget = SEARCH_BUDGETS[(replicate // len(SCALES)) % len(SEARCH_BUDGETS)]
        signal_band = ("below", "boundary", "above")[
            (replicate // (len(SCALES) * len(SEARCH_BUDGETS))) % 3
        ]
        seed = _case_seed(root_seed, family[0], replicate, "data")
        instance, truth = generate_case(seed, family, scale, budget, signal_band)
        yield {
            "instance": instance,
            "truth": truth,
            "candidate_seed": _case_seed(root_seed, family[0], replicate, "candidate")
            % (2**31),
        }


def build_suite(root_seed: int, reps_per_family: int) -> list[dict]:
    return list(iter_suite(root_seed, reps_per_family))
