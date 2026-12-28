"""Starter: linear score with unweighted same-class calibration."""
from __future__ import annotations
import numpy as np


def solve(instance: dict, seed: int, config: dict) -> dict:
    del seed
    x = np.asarray(instance["training_x"], dtype=float)
    y = (np.asarray(instance["training_y"]) >= instance["outcome_threshold"]).astype(float)
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
    design = np.column_stack((np.ones(len(x)), (x - center) / scale))
    penalty = np.eye(design.shape[1]) * float(config.get("ridge", 1.0))
    penalty[0, 0] = 0
    coefficient = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    cal = np.asarray(instance["calibration_x"], dtype=float)
    target = np.asarray(instance["target_x"], dtype=float)
    null = np.asarray(instance["calibration_y"]) < instance["outcome_threshold"]
    cal_score = (np.column_stack((np.ones(len(cal)), (cal - center) / scale)) @ coefficient)[null]
    score = np.column_stack((np.ones(len(target)), (target - center) / scale)) @ coefficient
    p = (1 + (cal_score[:, None] >= score[None, :]).sum(axis=0)) / (len(cal_score) + 1)
    sorted_p = np.sort(p)
    decisions = {}
    for q in instance["q_levels"]:
        passed = np.flatnonzero(sorted_p <= q * np.arange(1, len(p) + 1) / len(p))
        decisions[f"{q:.2f}"] = np.flatnonzero(p <= sorted_p[passed[-1]]).tolist() if len(passed) else []
    return {"selected": decisions}
