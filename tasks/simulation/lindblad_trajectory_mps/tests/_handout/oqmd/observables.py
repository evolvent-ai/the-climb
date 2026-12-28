"""Scored observables: canonical construction and evaluation.

An observable descriptor is one of

* ``{"name": .., "kind": "one_site", "op": "X"|"Y"|"Z", "site": i}``
* ``{"name": .., "kind": "two_site", "op": "XX"|"YY"|"ZZ"}``  (central bond)
* ``{"name": .., "kind": "linear", "op": "X"|"Y"|"Z", "weights": [w_0..w_{L-1}]}``

Descriptors live in the case spec, so the reference solver and the trajectory
worker evaluate byte-identical definitions.
"""
from __future__ import annotations

import numpy as np


def scored_sites(length: int):
    """``S(L) = {0, floor(L/4), L/2-1, L/2, floor(3L/4), L-1}`` (sorted, unique)."""
    raw = {0, length // 4, length // 2 - 1, length // 2, (3 * length) // 4,
           length - 1}
    return sorted(s for s in raw if 0 <= s < length)


def build_observables(model: str, length: int):
    """The canonical scored-observable list for a case."""
    sites = scored_sites(length)
    obs = []
    if model == "tfim":
        for i in sites:
            obs.append({"name": f"X_{i}", "kind": "one_site", "op": "X", "site": i})
        for i in sites:
            obs.append({"name": f"Z_{i}", "kind": "one_site", "op": "Z", "site": i})
        obs.append({"name": "XX_c", "kind": "two_site", "op": "XX"})
        obs.append({"name": "ZZ_c", "kind": "two_site", "op": "ZZ"})
        obs.append({"name": "M_x", "kind": "linear", "op": "X",
                    "weights": [1.0 / length] * length})
        obs.append({"name": "M_z_stag", "kind": "linear", "op": "Z",
                    "weights": [((-1.0) ** i) / length for i in range(length)]})
    elif model == "xxx":
        for i in sites:
            obs.append({"name": f"Z_{i}", "kind": "one_site", "op": "Z", "site": i})
        obs.append({"name": "XX_c", "kind": "two_site", "op": "XX"})
        obs.append({"name": "YY_c", "kind": "two_site", "op": "YY"})
        obs.append({"name": "ZZ_c", "kind": "two_site", "op": "ZZ"})
        half = length // 2
        obs.append({"name": "Zbar_left", "kind": "linear", "op": "Z",
                    "weights": [1.0 / half if i < half else 0.0
                                for i in range(length)]})
        obs.append({"name": "Zbar_right", "kind": "linear", "op": "Z",
                    "weights": [1.0 / half if i >= half else 0.0
                                for i in range(length)]})
    else:  # pragma: no cover - guarded by the case loader
        raise ValueError(f"unknown model {model!r}")
    return obs


def evaluate(observables, ex, ey, ez, pair):
    """Assemble the observable vector from one-site and central-bond values."""
    axis = {"X": ex, "Y": ey, "Z": ez}
    out = np.empty(len(observables), dtype=np.float64)
    for k, ob in enumerate(observables):
        kind = ob["kind"]
        if kind == "one_site":
            out[k] = axis[ob["op"]][int(ob["site"])]
        elif kind == "two_site":
            out[k] = pair[ob["op"]]
        elif kind == "linear":
            out[k] = float(np.dot(np.asarray(ob["weights"], dtype=np.float64),
                                  axis[ob["op"]]))
        else:  # pragma: no cover
            raise ValueError(f"unknown observable kind {kind!r}")
    return out
