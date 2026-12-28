"""Full graph research panel with replicated nulls and ESSC-scale controls."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator

import numpy as np

PANEL_VERSION = "frontierstats-p7-conditional-localization-v5"
COUNT_CONTRACT_REVISION = "half-core-paper-er480-v1"
SCIENTIFIC_LEVEL = 3
REFERENCE_BOUNDS_SOURCE = "fixed_nominal_contract"
SCALES = ("small", "medium", "large")
SEARCH_BUDGETS = (4,)
SIGNAL_BANDS = ("below", "boundary", "above")
VARIANT_MODES = (
    "moderate_degree_dispersion",
    "community_overlap",
    "hub_contamination",
)

_LEVEL_STRATA = {
    1: (
        ("er_null_sparse", "er", "null"),
        ("er_null_moderate", "er", "null"),
        ("er_connected_dense", "er", "dense"),
    ),
    2: (
        ("expected_degree_null", "expected_degree", "null"),
        ("dcbm_null", "dcbm", "null"),
        ("expected_degree_connected_dense", "expected_degree", "dense"),
        ("dcbm_connected_clique", "dcbm", "clique"),
    ),
    3: (
        ("expected_degree_null", "expected_degree", "null"),
        ("dcbm_null", "dcbm", "null"),
        ("expected_degree_connected_dense", "expected_degree", "dense"),
        ("dcbm_connected_clique", "dcbm", "clique"),
        ("dcbm_shifted_block", "dcbm", "shifted_block"),
    ),
}
CORE_STRATUM_DEFINITIONS = _LEVEL_STRATA[SCIENTIFIC_LEVEL]
# Community-cell replication; the ER-null total is allocated independently.
PAPER_REPETITIONS_PER_SETTING = 12
PAPER_REPETITIONS = {"essc_er_null": 480, "essc_single_community": 180}
PAPER_CELL_COUNTS = {"essc_er_null": 10, "essc_single_community": 15}
STRATUM_DEFINITIONS = CORE_STRATUM_DEFINITIONS + (
    ("essc_er_null", "er", "null"),
    ("essc_single_community", "er", "dense"),
)
STRATA = tuple(item[0] for item in STRATUM_DEFINITIONS)
_STRATUM_MAP = {item[0]: item for item in STRATUM_DEFINITIONS}
FAMILY_DEFINITIONS = tuple(
    {
        "family_id": f"{stratum[0]}:{mode}",
        "stratum": stratum[0],
        "background": stratum[1],
        "plant": stratum[2],
        "variant": variant,
        "structural_mode": mode,
    }
    for stratum in CORE_STRATUM_DEFINITIONS
    for variant, mode in enumerate(VARIANT_MODES)
)
FAMILY_DEFINITIONS += tuple(
    {
        "family_id": f"{stratum}:paper_control",
        "stratum": stratum,
        "background": "er",
        "plant": "null" if stratum == "essc_er_null" else "dense",
        "variant": 0,
        "structural_mode": "paper_control",
    }
    for stratum in PAPER_REPETITIONS
)
HIDDEN_FAMILY_COUNT = len(FAMILY_DEFINITIONS)
FAMILY_DEFINITION_SHA256 = hashlib.sha256(
    json.dumps(FAMILY_DEFINITIONS, sort_keys=True, separators=(",", ":")).encode()
).hexdigest()

SCREEN_REPS_PER_STRATUM = 108
FINAL_REPS_PER_STRATUM = 648
REFERENCE_REPS_PER_STRATUM = 1944
LOOP_TEST_REPS_PER_STRATUM = FINAL_REPS_PER_STRATUM
STABILITY_DATASETS_PER_STRATUM = 3
STABILITY_SEEDS_PER_DATASET = 3

_SCALE_RANGE = {
    1: {"small": (52, 69), "medium": (80, 105), "large": (112, 145)},
    2: {"small": (60, 81), "medium": (96, 129), "large": (144, 185)},
    3: {"small": (72, 97), "medium": (120, 161), "large": (176, 241)},
}


def _seed(root: int, purpose: str, stratum: str, replicate: int) -> int:
    payload = f"{PANEL_VERSION}:{root:064x}:{purpose}:{stratum}:{replicate}"
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big")


def _background(
    rng: np.random.Generator, n: int, kind: str, variant: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    attributes = (
        (rng.standard_t(df=5, size=(n, 1)) / math.sqrt(5.0 / 3.0))
        if SCIENTIFIC_LEVEL == 3
        else np.empty((n, 0), dtype=np.float64)
    )
    groups = np.zeros(n, dtype=int)
    if kind == "er":
        average_degree = (4.8, 7.0, 9.5)[variant]
        probability = min(0.28, average_degree / max(n - 1, 1))
        probabilities = np.full((n, n), probability)
    elif kind == "expected_degree":
        exponent = (3.4, 2.9, 2.5)[variant]
        weights = np.minimum(rng.pareto(exponent, size=n) + 1.0, 6.0)
        if variant == 2:
            weights[rng.choice(n, size=max(1, n // 30), replace=False)] *= 1.8
        target_degree = (6.5, 8.5, 10.5)[variant]
        probabilities = (
            target_degree * np.outer(weights, weights) / max(np.sum(weights), 1.0)
        )
        probabilities = np.clip(probabilities, 0.0, 0.58)
        probability = float(np.mean(probabilities[np.triu_indices(n, 1)]))
    elif kind == "dcbm":
        group_count = (3, 4, 5)[variant]
        groups = rng.integers(0, group_count, size=n)
        weights = np.clip(rng.gamma(shape=2.2, scale=0.55, size=n), 0.25, 3.2)
        base = (5.8, 7.0, 8.3)[variant] / max(n - 1, 1)
        within, between = ((2.6, 0.52), (2.0, 0.78), (1.62, 0.95))[variant]
        block = np.where(groups[:, None] == groups[None, :], within, between)
        probabilities = np.clip(base * block * np.outer(weights, weights), 0.0, 0.62)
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


def _support(
    rng: np.random.Generator,
    n: int,
    attributes: np.ndarray,
    groups: np.ndarray,
    plant: str,
    variant: int,
) -> np.ndarray:
    size_factor = (1.25, 1.60, 2.00)[variant]
    size = int(np.clip(round(size_factor * math.sqrt(n)), 7, max(7, n // 3)))
    if plant == "shifted_block" and int(groups.max()) > 0:
        if variant == 2:
            first = np.flatnonzero(groups == 0)
            second = np.flatnonzero(groups == 1)
            pool = np.concatenate(
                (first[: max(1, size // 2)], second[: max(1, size - size // 2)])
            )
        else:
            label = int(rng.integers(0, int(groups.max()) + 1))
            pool = np.flatnonzero(groups == label)
        if len(pool) >= size:
            return rng.choice(pool, size=size, replace=False)
    return rng.choice(n, size=size, replace=False)


def _plant(
    rng: np.random.Generator,
    adjacency: np.ndarray,
    attributes: np.ndarray,
    groups: np.ndarray,
    plant: str,
    variant: int,
    signal_band: str,
) -> tuple[list[int], float]:
    if plant == "null":
        return [], 0.0
    support = np.asarray(
        _support(rng, len(adjacency), attributes, groups, plant, variant), dtype=int
    )
    multiplier = {"below": 0.72, "boundary": 1.0, "above": 1.34}[signal_band]
    subgraph = adjacency[np.ix_(support, support)]
    existing = float(np.mean(subgraph[np.triu_indices(len(support), 1)]))
    boundary = math.sqrt(
        max(existing, 0.015) * math.log(max(len(adjacency), 3)) / max(len(support), 2)
    )
    plant_factor = {
        "dense": 1.38,
        "clique": 2.55,
        "shifted_block": 1.55,
    }[plant]
    target_probability = (
        1.0
        if plant == "clique"
        else min(0.98, existing + plant_factor * multiplier * boundary)
    )
    for position, u in enumerate(support):
        for v in support[position + 1 :]:
            if rng.random() < target_probability:
                adjacency[u, v] = adjacency[v, u] = 1
    path = support.copy()
    rng.shuffle(path)
    for u, v in zip(path[:-1], path[1:], strict=True):
        adjacency[u, v] = adjacency[v, u] = 1
    if SCIENTIFIC_LEVEL == 3:
        attributes[support, 0] += (0.45 + 0.12 * variant) * multiplier
    return sorted(int(value) for value in support), float(multiplier)


def generate_case(
    seed: int,
    stratum: str,
    scale: str = "medium",
    variant: int = 0,
    search_budget: int = 4,
    signal_band: str = "boundary",
) -> tuple[dict, dict]:
    if stratum not in _STRATUM_MAP or scale not in SCALES:
        raise ValueError("unknown hidden family expected_degree")
    if not 0 <= variant < len(VARIANT_MODES) or search_budget not in SEARCH_BUDGETS:
        raise ValueError("invalid hidden family variant or budget")
    rng = np.random.default_rng(seed)
    _, background_kind, plant_kind = _STRATUM_MAP[stratum]
    low, high = _SCALE_RANGE[SCIENTIFIC_LEVEL][scale]
    n = int(rng.integers(low, high))
    adjacency, attributes, groups, edge_probability, probabilities = _background(
        rng, n, background_kind, variant
    )
    planted, signal_strength = _plant(
        rng, adjacency, attributes, groups, plant_kind, variant, signal_band
    )
    return _assemble_case(
        rng,
        n,
        adjacency,
        attributes,
        probabilities,
        edge_probability,
        stratum,
        scale,
        variant,
        search_budget,
        signal_band,
        planted,
        signal_strength,
        background_kind,
        plant_kind,
    )


def _assemble_case(
    rng,
    n,
    adjacency,
    attributes,
    probabilities,
    edge_probability,
    stratum,
    scale,
    variant,
    search_budget,
    signal_band,
    planted,
    signal_strength,
    background_kind,
    plant_kind,
):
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
    family_id = (
        f"{stratum}:paper_control"
        if stratum in PAPER_REPETITIONS
        else f"{stratum}:{VARIANT_MODES[variant]}"
    )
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
        "search_budget": search_budget,
        "calibration_mode": "conditional_randomization",
        "known_edge_probability": None,
    }
    truth = {
        "stratum": stratum,
        "family_id": family_id,
        "scale": scale,
        "budget_tier": str(search_budget),
        "signal_band": "null" if not planted else signal_band,
        "signal_strength": signal_strength,
        "background_kind": background_kind,
        "plant_kind": plant_kind,
        "is_null": int(not planted),
        "planted": planted,
        "dataset_id": f"{family_id}:{scale}:{inference_mask_seed}",
        "stability_only": False,
    }
    return instance, truth


def scales_for(stratum: str) -> tuple[str, ...]:
    if stratum == "essc_er_null":
        return ("n1000",)
    if stratum == "essc_single_community":
        return ("n2000",)
    return SCALES


def replicate_range(stratum: str, start: int, count: int, purpose: str) -> range:
    if stratum not in PAPER_REPETITIONS:
        return range(start, start + count)
    # Integer allocation gives the same full panel when screen + confirm are
    # concatenated, and preserves every paper cell in independent calibration.
    numerator = PAPER_REPETITIONS[stratum]
    return range(
        start * numerator // FINAL_REPS_PER_STRATUM,
        (start + count) * numerator // FINAL_REPS_PER_STRATUM,
    )


def suite_size(reps: int, *, start: int = 0, purpose: str = "final") -> int:
    return sum(len(replicate_range(s, start, reps, purpose)) for s in STRATA)


def _connected(adjacency) -> bool:
    reached = {0}
    pending = [0]
    while pending:
        node = pending.pop()
        added = set(map(int, np.flatnonzero(adjacency[node]))) - reached
        reached.update(added)
        pending.extend(added)
    return len(reached) == len(adjacency)


def paper_case(seed: int, stratum: str, replicate: int) -> tuple[dict, dict]:
    """ESSC paper parameter grids; connected-support conditioning is explicit."""
    rng = np.random.default_rng(seed)
    if stratum == "essc_er_null":
        n = 1000
        degree = 10 * (1 + replicate % 10)
        fraction = 0.0
        planted = []
        probability = degree / (n - 1)
        scale = "n1000"
    else:
        n = 2000
        cell = replicate % 15
        degree = (30, 40, 50)[cell // 5]
        fraction = (0.01, 0.05, 0.10, 0.20, 0.30)[cell % 5]
        k = round(n * fraction)
        probability = degree / (n - 1 + 9 * k * (k - 1) / n)
        planted = sorted(map(int, rng.choice(n, k, replace=False)))
        scale = "n2000"
    probabilities = np.full((n, n), probability)
    adjacency = _sample_adjacency(rng, probabilities)
    if planted:
        # The task requests connected supports. Rejection sampling conditions
        # the paper's G(k, 10*p_out) community on connectivity, without adding
        # forced path edges or claiming an unmodified ESSC reproduction.
        for _ in range(128):
            block = _sample_adjacency(
                rng, np.full((len(planted), len(planted)), 10 * probability)
            )
            if _connected(block):
                adjacency[np.ix_(planted, planted)] = block
                break
        else:
            raise RuntimeError("connected paper community generation failed")
    attributes = rng.standard_t(5, (n, 1)) / math.sqrt(5 / 3)
    instance, truth = _assemble_case(
        rng,
        n,
        adjacency,
        attributes,
        probabilities,
        probability,
        stratum,
        scale,
        0,
        SEARCH_BUDGETS[0],
        "paper_ratio_10",
        planted,
        10.0 if planted else 0.0,
        "er",
        "dense" if planted else "null",
    )
    truth.update(
        source="ESSC-2014-section-4",
        expected_average_degree=degree,
        community_fraction=fraction,
        probability_ratio=10.0 if planted else 1.0,
    )
    return instance, truth


def iter_suite(
    root_seed: int,
    reps_per_stratum: int,
    *,
    start: int = 0,
    purpose: str = "final",
) -> Iterator[dict]:
    if root_seed < 0 or reps_per_stratum < 1 or start < 0:
        raise ValueError("invalid suite arguments")
    descriptors = [
        (stratum, replicate)
        for stratum in STRATA
        for replicate in replicate_range(stratum, start, reps_per_stratum, purpose)
    ]
    np.random.default_rng(_seed(root_seed, purpose, "order", start)).shuffle(
        descriptors
    )
    for stratum, replicate in descriptors:
        variant = replicate % len(VARIANT_MODES)
        scale = SCALES[(replicate // len(VARIANT_MODES)) % len(SCALES)]
        budget = SEARCH_BUDGETS[
            (replicate // (len(VARIANT_MODES) * len(SCALES))) % len(SEARCH_BUDGETS)
        ]
        signal_band = SIGNAL_BANDS[
            (replicate // (len(VARIANT_MODES) * len(SCALES) * len(SEARCH_BUDGETS)))
            % len(SIGNAL_BANDS)
        ]
        case_seed = _seed(root_seed, purpose, stratum, replicate)
        if stratum in PAPER_REPETITIONS:
            instance, truth = paper_case(case_seed, stratum, replicate)
        else:
            instance, truth = generate_case(
                case_seed, stratum, scale, variant, budget, signal_band
            )
        truth["dataset_id"] = f"{stratum}:{scale}:{replicate}"
        yield {
            "instance": instance,
            "truth": truth,
            "candidate_seed": _seed(root_seed, "candidate", stratum, replicate)
            % (2**31),
        }


def screen_suite(root_seed: int):
    return iter_suite(root_seed, SCREEN_REPS_PER_STRATUM, purpose="final")


def confirm_suite(root_seed: int):
    return iter_suite(
        root_seed,
        FINAL_REPS_PER_STRATUM - SCREEN_REPS_PER_STRATUM,
        start=SCREEN_REPS_PER_STRATUM,
        purpose="final",
    )


def final_suite(root_seed: int):
    return iter_suite(root_seed, FINAL_REPS_PER_STRATUM, purpose="final")


def loop_test_suite(root_seed: int):
    return final_suite(root_seed)


def stability_suite(root_seed: int):
    for stratum in STRATA:
        for dataset in range(STABILITY_DATASETS_PER_STRATUM):
            variant = dataset % len(VARIANT_MODES)
            scale = SCALES[dataset % len(SCALES)]
            seed = _seed(root_seed, "stability-data", stratum, dataset)
            if stratum in PAPER_REPETITIONS:
                instance, truth = paper_case(seed, stratum, dataset * (3 if stratum == "essc_er_null" else 7))
            else:
                instance, truth = generate_case(
                    seed, stratum, scale, variant, SEARCH_BUDGETS[0], "boundary"
                )
            truth["dataset_id"] = f"stability:{stratum}:{dataset}"
            truth["stability_only"] = True
            for candidate_index in range(STABILITY_SEEDS_PER_DATASET):
                yield {
                    "instance": instance,
                    "truth": dict(truth),
                    "candidate_seed": _seed(
                        root_seed,
                        f"stability-candidate-{dataset}",
                        stratum,
                        candidate_index,
                    )
                    % (2**31),
                }


def build_suite(root_seed: int, reps_per_stratum: int) -> list[dict]:
    return list(iter_suite(root_seed, reps_per_stratum))


def panel_fingerprint(root_seed: int, purpose: str) -> str:
    payload = f"{PANEL_VERSION}:{FAMILY_DEFINITION_SHA256}:{purpose}:{root_seed:064x}"
    return hashlib.sha256(payload.encode()).hexdigest()
