"""Fixed, metered conditional-generator routes available to submissions."""

from __future__ import annotations

import os
import struct

import numpy as np


def _basis(z: np.ndarray, route: str, z_types: list[str]) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=np.float64), -4.0, 4.0)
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


def _scale_basis(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=np.float64), -4.0, 4.0)
    columns = [np.ones(len(z), dtype=np.float64)]
    columns.extend(
        np.minimum(np.abs(z[:, index]), 2.5)
        for index in range(min(z.shape[1], 3))
    )
    return np.column_stack(columns)


def _solve_ridge(
    design: np.ndarray,
    values: np.ndarray,
    ridge: float,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    observation_weight = (
        np.ones(len(values), dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    system = design.T @ (observation_weight[:, None] * design)
    system += ridge * np.eye(design.shape[1], dtype=np.float64)
    right = design.T @ (observation_weight * values)
    try:
        coefficient = np.linalg.solve(system, right)
        if np.all(np.isfinite(coefficient)):
            return coefficient
    except np.linalg.LinAlgError:
        pass
    scale = max(float(np.max(np.abs(system))), 1.0)
    return np.linalg.lstsq(system / scale, right / scale, rcond=1e-12)[0]


class ConditionalGenerator:
    """Learn source-assisted X|Z models and meter generated scalar draws."""

    def __init__(self, instance: dict, seed: int, meter_fd: int | None = None):
        self._instance = instance
        self._rng = np.random.default_rng(int(seed) ^ 0x5EEDC17)
        self._budget = int(instance["generator_budget"])
        self._draws = 0
        self._meter_fd = meter_fd
        self._models: dict[
            str, tuple[np.ndarray, np.ndarray, np.ndarray | None]
        ] = {}

    @property
    def calls(self) -> int:
        return self._draws

    @property
    def remaining(self) -> int:
        return self._budget - self._draws

    def _fit(
        self, route: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        if route not in {"linear", "nonlinear"}:
            raise ValueError("route must be 'linear' or 'nonlinear'")
        if route in self._models:
            return self._models[route]
        source = self._instance["source"]
        z_types = list(self._instance["feature_types"]["z"])
        source_z = np.asarray(source["z"], dtype=np.float64)
        source_x = np.asarray(source["x"], dtype=np.float64)
        source_design = _basis(source_z, route, z_types)
        ridge = 0.08 if route == "linear" else 0.14
        binary = self._instance["feature_types"]["x"] == "binary"
        if binary:
            coefficient = np.zeros(source_design.shape[1], dtype=np.float64)
            for _ in range(10):
                linear = np.clip(source_design @ coefficient, -8.0, 8.0)
                fitted = 1.0 / (1.0 + np.exp(-linear))
                variance = np.maximum(fitted * (1.0 - fitted), 0.03)
                working = linear + (source_x - fitted) / variance
                updated = _solve_ridge(
                    source_design, working, ridge, weights=variance
                )
                if float(np.linalg.norm(updated - coefficient)) <= 1e-7:
                    coefficient = updated
                    break
                coefficient = updated
            residuals = np.zeros(1, dtype=np.float64)
            variance_coefficient = None
        else:
            coefficient = _solve_ridge(source_design, source_x, ridge)
            fitted = source_design @ coefficient
            raw_residuals = source_x - fitted
            variance_coefficient = _solve_ridge(
                _scale_basis(source_z),
                np.abs(raw_residuals) * np.sqrt(np.pi / 2.0),
                0.35,
            )
            source_scale = np.clip(
                _scale_basis(source_z) @ variance_coefficient, 0.30, 3.0
            )
            residuals = raw_residuals / source_scale
        residuals = residuals - float(np.mean(residuals))
        model = (coefficient, residuals, variance_coefficient)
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
        coefficient, residuals, variance_coefficient = self._fit(route)
        design = _basis(query, route, list(self._instance["feature_types"]["z"]))
        location = design @ coefficient
        if self._instance["feature_types"]["x"] == "binary":
            probability = 1.0 / (1.0 + np.exp(-np.clip(location, -8.0, 8.0)))
            probability = np.clip(probability, 0.02, 0.98)
            sampled = self._rng.binomial(
                1, probability, size=(draws, len(query))
            ).astype(np.float64)
        else:
            if variance_coefficient is None:
                raise RuntimeError("continuous generator has no variance model")
            scale = np.clip(_scale_basis(query) @ variance_coefficient, 0.30, 3.0)
            residual_draws = self._rng.choice(
                residuals, size=(draws, len(query)), replace=True
            )
            sampled = location[None, :] + scale[None, :] * residual_draws
        if self._meter_fd is not None:
            os.write(self._meter_fd, struct.pack("!I", requested))
        self._draws += requested
        return sampled
