"""Refine the location and direction of a transition in warp curvature."""

from __future__ import annotations

import numpy as np

from .warp_fit import kink_template


class Zoom:
    def __init__(self, count=9, half=2.9):
        self.mid = 0.5 * (count - 1)
        self.offsets = np.linspace(-half, half, 201)
        self.shapes = []
        self.scales = np.geomspace(1e-09, 0.5, 40)
        loc = np.arange(count) - self.mid - self.offsets[:, None]
        for eps in self.scales:
            shapes = np.concatenate(
                [np.diff(kink_template(loc, eps, sign), n=4) for sign in (1, -1)]
            )
            self.shapes.append(shapes / np.maximum(1e-40, np.linalg.norm(shapes, axis=1)[:, None]))

    def fit(self, grads, step):
        mat = np.diff(grads, axis=0, n=4)
        shape = self.shapes[np.argmin(abs(np.log(np.maximum(step, 1e-14) / self.scales)))]
        dots = shape @ mat
        power = np.einsum("ij,ij->i", dots, dots)
        top = np.argmax(power)
        return (
            self.offsets[top % len(self.offsets)],
            dots[top] / max(1e-80, np.sqrt(power[top])),
            power[top] / max(1e-160, np.sum(mat**2)),
            1 if top < len(self.offsets) else -1,
        )
