"""Fixed, metered conditional-generator routes available to submissions."""

from __future__ import annotations

import os
import struct

import numpy as np


def _basis(z: np.ndarray, route: str, z_types: list[str]) -> np.ndarray:
    columns = [np.ones(len(z)), *[z[:, index] for index in range(z.shape[1])]]
    if route == "nonlinear":
        continuous = [
            index for index, kind in enumerate(z_types) if kind == "continuous"
        ]
        columns.extend(z[:, index] ** 2 for index in continuous[:12])
        columns.extend(np.sin(z[:, index]) for index in continuous[:8])
        active = list(range(min(z.shape[1], 6)))
        columns.extend(
            z[:, left] * z[:, right]
            for offset, left in enumerate(active)
            for right in active[offset + 1 :]
        )
    return np.column_stack(columns)


class ConditionalGenerator:
    """Learn source-assisted X|Z models and meter generated scalar draws."""

    def __init__(self, instance: dict, seed: int, meter_fd: int | None = None):
        self._instance = instance
        self._rng = np.random.default_rng(int(seed) ^ 0x5EEDC17)
        self._budget = int(instance["generator_budget"])
        self._draws = 0
        self._meter_fd = meter_fd
        self._models: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    @property
    def calls(self) -> int:
        return self._draws

    @property
    def remaining(self) -> int:
        return self._budget - self._draws

    def _fit(self, route: str) -> tuple[np.ndarray, np.ndarray]:
        if route not in {"linear", "nonlinear"}:
            raise ValueError("route must be 'linear' or 'nonlinear'")
        if route in self._models:
            return self._models[route]
        source = self._instance["source"]
        target = self._instance["target"]
        z_types = list(self._instance["feature_types"]["z"])
        source_z = np.asarray(source["z"], dtype=np.float64)
        target_z = np.asarray(target["z"], dtype=np.float64)
        source_x = np.asarray(source["x"], dtype=np.float64)
        target_x = np.asarray(target["x"], dtype=np.float64)
        source_design = _basis(source_z, route, z_types)
        target_design = _basis(target_z, route, z_types)
        source_weight = 0.35
        design = np.vstack((target_design, np.sqrt(source_weight) * source_design))
        values = np.concatenate((target_x, np.sqrt(source_weight) * source_x))
        ridge = 0.08 if route == "linear" else 0.14
        coefficient = np.linalg.solve(
            design.T @ design + ridge * np.eye(design.shape[1]), design.T @ values
        )
        fitted = target_design @ coefficient
        residuals = target_x - fitted
        residuals = residuals - float(np.mean(residuals))
        model = (coefficient, residuals)
        self._models[route] = model
        return model

    def sample_x(self, route: str, z: object, draws: int) -> np.ndarray:
        query = np.asarray(z, dtype=np.float64)
        if query.ndim != 2 or query.shape[1] != len(
            self._instance["feature_types"]["z"]
        ):
            raise ValueError("z must be a two-dimensional array with the task width")
        draws = int(draws)
        requested = draws * len(query)
        if draws < 1 or requested > self.remaining:
            raise ValueError("conditional-generator budget exceeded")
        if route == "exact":
            manifest = self._instance.get("known_model_x")
            if not isinstance(manifest, dict):
                raise ValueError("known model-X manifest is missing")
            transformed = np.clip(query, -4.0, 4.0)
            coefficient = np.asarray(manifest["ax"], dtype=np.float64)
            location = transformed @ coefficient
            if bool(manifest.get("nonlinear", False)):
                location += 0.55 * np.sin(transformed[:, 0])
                location += 0.30 * transformed[:, 1] * transformed[:, 2]
            scale = 0.65 + 0.18 * np.minimum(np.abs(query[:, 0]), 2.5)
            sampled = location[None, :] + scale[None, :] * self._rng.normal(
                size=(draws, len(query))
            )
            if self._meter_fd is not None:
                os.write(self._meter_fd, struct.pack("!I", requested))
            self._draws += requested
            return sampled
        coefficient, residuals = self._fit(route)
        design = _basis(query, route, list(self._instance["feature_types"]["z"]))
        location = design @ coefficient
        if self._instance["feature_types"]["x"] == "binary":
            probability = np.clip(location, 0.02, 0.98)
            sampled = self._rng.binomial(
                1, probability, size=(draws, len(query))
            ).astype(np.float64)
        else:
            residual_draws = self._rng.choice(
                residuals, size=(draws, len(query)), replace=True
            )
            sampled = location[None, :] + residual_draws
        if self._meter_fd is not None:
            os.write(self._meter_fd, struct.pack("!I", requested))
        self._draws += requested
        return sampled
