"""WCS hypothesis-conditional control."""
from __future__ import annotations
from prediction import predict_for_selection, estimate_ratio, stream_seed
from conformal import from_predictions


def solve(instance: dict, seed: int, config: dict) -> dict:
    predictions = predict_for_selection(instance, stream_seed(seed, "outcome"), ensemble=True)
    ratios, _ = estimate_ratio(instance, stream_seed(seed, "ratio"))
    selected = from_predictions(instance, predictions, ratios, same_class=True,
                                seed=stream_seed(seed, "selection"), nominal_fraction=float(config["nominal_fraction"]))
    return {"selected": selected}
