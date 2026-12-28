#!/usr/bin/env python3
"""Grader-side held-out panel and full-density numerical references.

Held-out here is FIXED, not resampled. The research question is "does a better
fixed-budget trajectory algorithm reduce the error on *these* dynamics", so the
hidden set is a frozen six-case panel spanning both Hamiltonian families evenly
(three each), the three physical noise groups (two cases each) and every initial
state that is non-trivial for its model. All six run at ``L = 10, T = 5``: the
panel varies physics, not size, because size is what the chi = 8 budget is
calibrated against. What is kept secret is the panel itself — the tuples below, the
reference arrays beside them, and the ``PF``/``HT`` seed labels — none of which
ever enters the agent image.

Each reference is a full-density numerical Lindblad solution, computed offline
by ``oqmd.exact`` and converged to about 1e-13 per output point (the agent uses
the same public module for visible cases — same code, different cases).
Regenerate them with::

    python3 tests/holdout.py --regenerate tests/data/hidden/reference.json

``E = 0`` is the definitional metric endpoint: exact agreement with the stored
arrays. The reference error is negligible on the task's score scale, but the
arrays are numerical rather than analytic solutions.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))

# (id, group, model, L, params, noise, init, T) — QC-private.
# Feedback panel (loop-test): original six tuples.
FEEDBACK_PANEL = [
    ("H1", "relaxation_dephasing", "tfim", 10, {"J": 1.0, "g": 1.0},
     {"minus": 0.004, "z": 0.006}, "all_zero", 5.0),
    # Was (xxx, neel, {minus:.005, z:.007}) and measured chi=8 RMSE 0.0546 against
    # 0.011-0.015 for its five peers, which -- the per-case statistic being a
    # SQUARED error -- gave it 93% of its group and 57% of the whole metric while
    # its partner H1 got 4%. Not a hard case: an impossible one. A Neel quench in
    # XXX grows entanglement past chi=8 and stays there, so the error saturates at
    # the size of the reference. Raising the rates to the top of the declared band
    # only moved it 0.0534 -> 0.0523. For XXX the usable initial state is therefore
    # domain_wall alone (all_zero is an eigenstate, hence static; Neel is beyond
    # reach), which is why all three XXX cases share it. Measured 0.01077 here.
    ("H2", "relaxation_dephasing", "xxx", 10, {"J": 1.0, "h": 1.0},
     {"minus": 0.006, "z": 0.007}, "domain_wall", 5.0),
    ("H3", "pump_loss_transport", "xxx", 10, {"J": 1.0, "h": 0.5},
     {"minus": 0.003, "plus": 0.002, "z": 0.005}, "domain_wall", 5.0),
    ("H4", "pump_loss_transport", "tfim", 10, {"J": 1.0, "g": 1.0},
     {"minus": 0.004, "plus": 0.002, "z": 0.006}, "domain_wall", 5.0),
    ("H5", "unital_monitoring", "tfim", 10, {"J": 1.0, "g": 1.0},
     {"x": 0.004, "y": 0.004, "z": 0.004}, "neel", 5.0),
    ("H6", "unital_monitoring", "xxx", 10, {"J": 1.0, "h": 1.0},
     {"x": 0.005, "z": 0.005}, "domain_wall", 5.0),
]

# Final scoring panel (verify.py): six disjoint tuples within the advertised
# support, spreading TFIM transverse fields across [0.7, 1.4] and varying
# initial states and noise rates across all six cases.
FINAL_PANEL = [
    ("F1", "relaxation_dephasing", "tfim", 10, {"J": 1.0, "g": 0.7},
     {"minus": 0.005, "z": 0.004}, "neel", 5.0),
    ("F2", "relaxation_dephasing", "xxx", 10, {"J": 1.0, "h": 0.65},
     {"minus": 0.004, "z": 0.005}, "domain_wall", 5.0),
    ("F3", "pump_loss_transport", "xxx", 10, {"J": 1.0, "h": 0.9},
     {"minus": 0.005, "plus": 0.003, "z": 0.004}, "domain_wall", 5.0),
    ("F4", "pump_loss_transport", "tfim", 10, {"J": 1.0, "g": 1.15},
     {"minus": 0.003, "plus": 0.003, "z": 0.005}, "all_zero", 5.0),
    ("F5", "unital_monitoring", "tfim", 10, {"J": 1.0, "g": 1.4},
     {"x": 0.005, "y": 0.003, "z": 0.006}, "domain_wall", 5.0),
    ("F6", "unital_monitoring", "xxx", 10, {"J": 1.0, "h": 0.75},
     {"x": 0.006, "z": 0.004}, "domain_wall", 5.0),
]


def _import_cases(handout_dir: str | None = None):
    """Import the FIXED case builder from the handout mirror (never from /app)."""
    candidates = [handout_dir] if handout_dir else []
    candidates += [os.path.join(_HERE, "_handout"),
                   os.environ.get("HANDOUT_DIR", ""),
                   os.path.join(os.path.dirname(_HERE), "environment")]
    for base in candidates:
        if base and os.path.isdir(os.path.join(base, "oqmd")):
            if base not in sys.path:
                sys.path.insert(0, base)
            import oqmd.cases as cases  # noqa: WPS433
            return cases
    raise ImportError("no oqmd package found in the handout mirror")


def _build_panel(panel, handout_dir: str | None = None):
    cases_mod = _import_cases(handout_dir)
    return [cases_mod.make_case(cid, group, model, length, params, noise, init, t)
            for cid, group, model, length, params, noise, init, t in panel]


def feedback_cases(handout_dir: str | None = None):
    """The six frozen feedback (loop-test) case specs."""
    return _build_panel(FEEDBACK_PANEL, handout_dir)


def final_cases(handout_dir: str | None = None):
    """The six frozen unseen final scoring case specs."""
    return _build_panel(FINAL_PANEL, handout_dir)


_PANELS = {"feedback": FEEDBACK_PANEL, "final": FINAL_PANEL}
_PANEL_HEADERS = {"feedback": "hidden", "final": "final"}


def hidden_cases(handout_dir: str | None = None):
    """Legacy helper returning the six frozen feedback case specs."""
    return feedback_cases(handout_dir)


def _load_reference(filename: str, tests_dir: str | None = None):
    path = (os.path.join(tests_dir, "data", "hidden", filename)
            if tests_dir else os.path.join(_HERE, "data", "hidden", filename))
    with open(path) as fh:
        doc = json.load(fh)
    return doc["cases"]


def feedback_reference(tests_dir: str | None = None):
    """Full-density numerical reference arrays for the feedback panel."""
    return _load_reference("reference.json", tests_dir)


def final_reference(tests_dir: str | None = None):
    """Full-density numerical reference arrays for the unseen final panel."""
    return _load_reference("final_reference.json", tests_dir)


def regenerate(out_path: str, handout_dir: str | None = None,
               panel: str = "feedback") -> None:
    """Recompute reference arrays for ``feedback`` or ``final`` (offline, slow)."""
    cases = _build_panel(_PANELS[panel], handout_dir)
    from oqmd.exact import evolve
    out = []
    for case in cases:
        times, values = evolve(case)
        out.append({"id": case["id"], "group": case["group"],
                    "times": times,
                    "observables": [ob["name"] for ob in case["observables"]],
                    "values": values})
        print(f"[reference] {panel}/{case['id']} done ({len(times)} output points)",
              file=sys.stderr)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump({"panel": _PANEL_HEADERS[panel], "source": "oqmd.exact", "cases": out}, fh)


if __name__ == "__main__":  # pragma: no cover - offline authoring path
    ap = argparse.ArgumentParser()
    ap.add_argument("--regenerate", metavar="OUT")
    ap.add_argument("--panel", choices=tuple(_PANELS), default="feedback")
    ap.add_argument("--handout-dir", default=None)
    args = ap.parse_args()
    if args.regenerate:
        regenerate(args.regenerate, args.handout_dir, panel=args.panel)
    else:
        for c in _build_panel(_PANELS[args.panel], args.handout_dir):
            print(c["id"], c["group"], c["model"], "L=%d" % c["L"], "T=%g" % c["T"],
                  len(c["observables"]), "observables")
