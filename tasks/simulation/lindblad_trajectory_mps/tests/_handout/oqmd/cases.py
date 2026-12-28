"""Case specification: the frozen description of one scored dynamics problem.

A case spec is plain JSON so the full-density reference solver, the trajectory worker
and the grader all read byte-identical definitions. Nothing in a spec reveals a
reference value; the hidden reference arrays live grader-side only.

Initial states (site 0 first, ``Z|0> = +|0>``):

``all_zero``      ``|0>^L``
``neel``          ``|0101...01>``
``domain_wall``   ``|0>^(L/2) |1>^(L/2)``
"""
from __future__ import annotations

from .observables import build_observables

DT = 0.1
OUTPUT_DT = 0.2
N_IDENTITIES = 128
CHI_MAX = 8

MODELS = ("tfim", "xxx")
INIT_STATES = ("all_zero", "neel", "domain_wall")
GROUPS = ("relaxation_dephasing", "pump_loss_transport", "unital_monitoring")


def init_bits(name: str, length: int):
    if name == "all_zero":
        return [0] * length
    if name == "neel":
        return [i % 2 for i in range(length)]
    if name == "domain_wall":
        half = length // 2
        return [0] * half + [1] * (length - half)
    raise ValueError(f"unknown initial state {name!r}")


def make_case(case_id: str, group: str, model: str, length: int, params: dict,
              noise: dict, init: str, total_time: float,
              n_identities: int = N_IDENTITIES) -> dict:
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}")
    if group not in GROUPS:
        raise ValueError(f"unknown scoring group {group!r}")
    if length % 2 != 0 or length < 4:
        raise ValueError("L must be even and at least 4")
    return {
        "id": case_id,
        "group": group,
        "model": model,
        "L": length,
        "params": {k: float(v) for k, v in params.items()},
        "noise": {k: float(v) for k, v in noise.items()},
        "init": init,
        "init_bits": init_bits(init, length),
        "T": float(total_time),
        "dt": DT,
        "output_dt": OUTPUT_DT,
        "n_identities": int(n_identities),
        "chi_max": CHI_MAX,
        "observables": build_observables(model, length),
    }


def load_panel(path):
    import json
    with open(path) as fh:
        data = json.load(fh)
    return data["cases"] if isinstance(data, dict) else data
