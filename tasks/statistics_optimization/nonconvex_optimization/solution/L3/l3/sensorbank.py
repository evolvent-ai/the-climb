"""Build windows for filtering short sampled gradient traces."""

from __future__ import annotations

import numpy as np


def windows(raw, length):
    return np.lib.stride_tricks.sliding_window_view(raw, length, axis=1).transpose(0, 1, 3, 2)
