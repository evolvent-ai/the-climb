#!/usr/bin/env python3
"""Public builder for the twelve visible development cases and their references.

    python3 /app/make_dev_panel.py --out /app/data

Everything about the visible panel is public: the tuples below, the exact
reference arrays, and the code that produces both. The hidden panel is built by
the *same* functions (``oqmd.cases.make_case`` and ``oqmd.exact.evolve``) from a
different, grader-side tuple list — same generative code, different cases and
different seed labels.

The visible cases are deliberately disjoint from the hidden ones in couplings,
rates and initial state, but they sit ON the declared hidden support -- L = 10,
T = 5, rates in [0.002, 0.007] -- so that what you measure here transfers. A
proxy built off that support would be worse than no proxy.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from oqmd.cases import make_case  # noqa: E402
from oqmd.exact import evolve  # noqa: E402

VISIBLE_PANEL = [
    ("D1", "relaxation_dephasing", "tfim", 10, {"J": 0.9, "g": 1.2},
     {"minus": 0.003, "z": 0.005}, "neel", 5.0),
    ("D2", "pump_loss_transport", "xxx", 10, {"J": 1.0, "h": 0.8},
     {"minus": 0.004, "plus": 0.003, "z": 0.004}, "domain_wall", 5.0),
    ("D3", "unital_monitoring", "tfim", 10, {"J": 1.1, "g": 0.9},
     {"x": 0.003, "y": 0.005, "z": 0.006}, "all_zero", 5.0),
    ("D4", "relaxation_dephasing", "tfim", 10, {"J": 1.1, "g": 0.8},
     {"minus": 0.005, "z": 0.003}, "domain_wall", 5.0),
    ("D5", "relaxation_dephasing", "xxx", 10, {"J": 0.9, "h": 0.7},
     {"minus": 0.004, "z": 0.006}, "domain_wall", 5.0),
    ("D6", "relaxation_dephasing", "xxx", 10, {"J": 1.1, "h": 1.2},
     {"minus": 0.007, "z": 0.003}, "domain_wall", 5.0),
    ("D7", "pump_loss_transport", "xxx", 10, {"J": 1.1, "h": 1.2},
     {"minus": 0.006, "plus": 0.004, "z": 0.002}, "domain_wall", 5.0),
    ("D8", "pump_loss_transport", "tfim", 10, {"J": 0.9, "g": 1.1},
     {"minus": 0.003, "plus": 0.004, "z": 0.005}, "neel", 5.0),
    ("D9", "pump_loss_transport", "tfim", 10, {"J": 1.2, "g": 0.8},
     {"minus": 0.006, "plus": 0.003, "z": 0.004}, "all_zero", 5.0),
    ("D10", "unital_monitoring", "tfim", 10, {"J": 0.8, "g": 1.2},
     {"x": 0.006, "y": 0.003, "z": 0.005}, "neel", 5.0),
    ("D11", "unital_monitoring", "xxx", 10, {"J": 0.9, "h": 0.7},
     {"x": 0.004, "z": 0.006}, "domain_wall", 5.0),
    ("D12", "unital_monitoring", "xxx", 10, {"J": 1.2, "h": 0.9},
     {"x": 0.006, "z": 0.003}, "domain_wall", 5.0),
]


def build_cases():
    return [make_case(cid, group, model, length, params, noise, init, t)
            for cid, group, model, length, params, noise, init, t in VISIBLE_PANEL]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(_HERE, "data"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cases = build_cases()
    with open(os.path.join(args.out, "panel.json"), "w") as fh:
        json.dump({"panel": "visible", "cases": cases}, fh, indent=1)
    refs = []
    for case in cases:
        times, values = evolve(case)
        refs.append({"id": case["id"], "group": case["group"], "times": times,
                     "observables": [ob["name"] for ob in case["observables"]],
                     "values": values})
        print(f"[reference] {case['id']}: L={case['L']} T={case['T']} "
              f"{len(times)} output points", file=sys.stderr)
    with open(os.path.join(args.out, "reference.json"), "w") as fh:
        json.dump({"panel": "visible", "source": "oqmd.exact", "cases": refs}, fh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
